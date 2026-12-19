"""Opaque geometric vegetation v2 for Nanite Foliage (Blender, CPU; driven by tools/run_veg_opaque_v2.py).

Why: UE 5.8 Nanite Foliage (ShapePreservation=Voxelize) builds its far-field voxels by tracing rays against triangles
(NaniteBuilder Cluster.cpp Voxelize: coverage = fraction of rays hitting geometry, material opacity is not seen), so
alpha-masked cards voxelise as solid slabs. Here every blade / leaf / spikelet is real geometry with an opaque material,
so the voxel aggregate keeps the true coverage, and opaque Nanite rasterises much cheaper than masked.

* Grass (8 biome types x 5 variants): the v1 clump plans (tools/generate_grass_clumps_v1_blender.py: card positions,
  heights, lean, footprint) are re-instantiated as tufts of tapered, drooping blades (each v1 leaf card -> BLADES_PER_CARD
  blades fanned in the card plane) and culms with geometric seed heads (each v1 panicle card -> culm + spikelets).
* Crops (corn, rice, wheat): the v1 crop plans (tools/generate_procedural_vegetation_v1_blender.py) with every alpha
  ribbon replaced by a lanceolate opaque ribbon (veg.strip patched); tubes (stalks) unchanged.
* Colour: no alpha textures. Each ribbon samples a palette texture (u = palette entry fixed per element, v = position
  along the element) built by run_veg_opaque_v2.py from the opaque texels of the v1 atlas (same colours as v1).
Writes FBX (LOD0 only: Nanite does the LOD) + _build/opaque_v2_assets.json + _build/<asset>.npz (geometry for the
top-view mean-colour estimate in the driver) + review panels.
Args: -- [--only grass,corn,...] [--no-render] [--samples 24]
"""
import bpy
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_procedural_vegetation_v1_blender as veg  # noqa: E402
import generate_grass_clumps_v1_blender as g1  # noqa: E402  (TYPES, plan_clump; its argv parsing is harmless)

ROOT = veg.ROOT
OUT = ROOT / 'data/assets/vegetation_opaque_v2'
PAL = OUT / 'palettes'
PANELS = ROOT / 'reports/screenshots/progress/nfol_panels'
Z = veg.Z
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


ONLY = set(arg('--only', '').split(',')) - {''}
DO_RENDER = '--no-render' not in argv
SAMPLES = int(arg('--samples', '24'))
NPAL = 64            # palette entries (texture width)
MAX_TRIS = 14000
MAX_PALM_TRIS = 90000

# Grass blade parameters per type (botanical priors for the blade form; heights/footprints/counts come from the v1 plans).
# width_m: leaf blade width; segs: rows along the blade; droop: gravity bend; fan_deg: spread of a tuft in its card plane.
BLADES = {
    'temperate_lawn': dict(width_m=.0035, segs=3, droop=.25, fan_deg=28, per_card=4),
    'temperate_meadow': dict(width_m=.005, segs=4, droop=.55, fan_deg=26, per_card=5),
    'tallgrass_prairie': dict(width_m=.007, segs=5, droop=1.0, fan_deg=22, per_card=5),
    'savanna_tussock': dict(width_m=.004, segs=4, droop=.6, fan_deg=30, per_card=5),
    'arid_sparse': dict(width_m=.0025, segs=4, droop=.35, fan_deg=34, per_card=5),
    'alpine_tussock': dict(width_m=.0022, segs=3, droop=.45, fan_deg=32, per_card=5),
    'tundra_sedge': dict(width_m=.003, segs=3, droop=.3, fan_deg=24, per_card=4),
    'wetland_sedge': dict(width_m=.008, segs=5, droop=.5, fan_deg=16, per_card=4),
}


def pal_u(entry):
    return (int(entry) % NPAL + .5) / NPAL


def ribbon(mb, P, S, widths, slot, u, hmax, rnd, v0=0., v1=1., point_tip=True, bulge=.3):
    """Opaque ribbon: rows along P with half-widths, tip collapsed to a point. Normals: face normal turned upward plus a
    lateral rounding term (blades shade softly, like a rolled leaf)."""
    n = len(P)
    T = [veg.nz(P[min(i + 1, n - 1)] - P[max(i - 1, 0)]) for i in range(n)]
    rows = []
    for i in range(n):
        v = v0 + (v1 - v0) * i / (n - 1)
        up = veg.nz(np.cross(S[i], T[i]))
        if up[2] < 0:
            up = -up
        col = (1., min(1., float(P[i][2]) / max(hmax, 1e-3)), rnd, 1.)
        if point_tip and i == n - 1:
            rows.append([(mb.v(P[i], veg.nz(up + .4 * T[i]), col), (u, v))])
            continue
        row = []
        for s in (-1., 1.):
            q = P[i] + S[i] * s * widths[i] / 2
            row.append((mb.v(q, veg.nz(up + S[i] * s * bulge), col), (u, v)))
        rows.append(row)
    for i in range(n - 1):
        a, b = rows[i], rows[i + 1]
        if len(b) == 1:
            mb.f([a[0][0], a[1][0], b[0][0]], [a[0][1], a[1][1], b[0][1]], slot)
        else:
            mb.f([a[0][0], a[1][0], b[1][0], b[0][0]], [a[0][1], a[1][1], b[1][1], b[0][1]], slot)


def lanceolate(t):
    """Leaf width profile: narrow base, widest ~30 %, tapering to the tip."""
    return min(1., .45 + 1.8 * t) * math.sqrt(max(0., 1 - t ** 1.8))


# ---------------------------------------------------------------------------
# grass
# ---------------------------------------------------------------------------
def mesh_grass(t, plan):
    cfg = g1.TYPES[t]; bl = BLADES[t]
    rng = np.random.default_rng(plan['seed'] + 99)
    mb = veg.MB()
    hmax = max(c['h'] for c in plan['cards'])
    for c in plan['cards']:
        right = np.array([math.cos(c['yaw']), math.sin(c['yaw']), 0.])
        nrm = np.array([-math.sin(c['yaw']), math.cos(c['yaw']), 0.])
        radial = c['pos'] / max(np.linalg.norm(c['pos']), 1e-6) if np.linalg.norm(c['pos']) > 1e-4 else nrm
        if c['kind'] == 'leaf':
            nb = bl['per_card']
            for b in range(nb):
                f = (b + rng.uniform(.15, .85)) / nb - .5            # position across the tuft (-.5 .. .5)
                base = c['pos'] + right * f * c['w'] * .7 + nrm * rng.normal(0, .004)
                fan = math.radians(bl['fan_deg']) * 2 * f + rng.normal(0, .08)
                d0 = veg.nz(Z + right * math.tan(fan) + nrm * math.tan(c['lean']) + radial * .25 * math.tan(abs(c['lean'])))
                L = c['h'] * rng.uniform(.5, 1.0)
                droop = bl['droop'] * rng.uniform(.6, 1.3) * (L / max(cfg['leaf_h'], 1e-3)) ** .5
                P, S = veg.blade_path(base, d0, L, droop, bl['segs'], rng, twist=rng.uniform(-.9, .9))
                n = len(P)
                widths = [bl['width_m'] * (1 - .85 * (i / (n - 1)) ** 1.5) for i in range(n)]
                ribbon(mb, P, S, widths, 0, pal_u(rng.integers(NPAL)), hmax, c['rnd'])
        else:  # culm + seed head of geometric spikelets
            H = c['h']
            d0 = veg.nz(Z + nrm * math.tan(c['lean']) * .6 + rng.normal(0, .03, 3))
            P, S = veg.blade_path(c['pos'], d0, H, .12 * rng.uniform(.5, 1.5), 4, rng)
            ribbon(mb, P, S, [max(.0018, bl['width_m'] * .45)] * len(P), 0, pal_u(rng.integers(NPAL)), hmax, c['rnd'], v0=0., v1=.85, point_tip=False, bulge=.6)
            top, axis = P[-1], veg.nz(P[-1] - P[-2])
            head = H * rng.uniform(.18, .3)
            nsp = int(rng.integers(9, 15))
            pu = pal_u(rng.integers(NPAL))
            for k in range(nsp):
                s = k / max(nsp - 1, 1)
                p = top - axis * head * (1 - s)
                az = rng.uniform(0, 2 * math.pi)
                out = veg.nz(np.cross(axis, np.array([math.cos(az), math.sin(az), 0.])) + 1e-6)
                ang = math.radians(rng.uniform(15, 45)) * (1 - .5 * s)
                d = veg.nz(axis * math.cos(ang) + out * math.sin(ang) - Z * .15 * (1 - s))
                ln = head * rng.uniform(.18, .32) * (1 - .4 * s)
                side = veg.nz(np.cross(d, out))
                Q = [p, p + d * ln * .45, p + d * ln]
                w = min(.006, max(.0025, ln * .12))
                ribbon(mb, Q, [side] * 3, [w * .5, w, 0.], 1, pu, hmax, c['rnd'], v0=s * .7, v1=s * .7 + .3)
    return mb


# ---------------------------------------------------------------------------
# crops: v1 plans with opaque lanceolate ribbons
# ---------------------------------------------------------------------------
_orig_strip = veg.strip
_STRIP_RNG = [np.random.default_rng(1)]
_STRIP_SCALE = {}


def opaque_strip(mb, pts, widths, side_dirs, mat, uv_cols=(0, 1), fold=0., normals_up=None, rnd=0., hmax=1., level=1., vrange=(0, 1)):
    pts = [np.asarray(p, float) for p in pts]
    n = len(pts)
    if n == 2:  # straight two-point cards (wheat ears): add a middle row so the ribbon can taper
        pts = [pts[0], .5 * (pts[0] + pts[1]), pts[1]]; side_dirs = [side_dirs[0]] * 3; widths = [widths[0]] * 3; n = 3
    k = _STRIP_SCALE.get(mat, 1.)
    w = [widths[i] * k * lanceolate(i / (n - 1)) for i in range(n)]
    ribbon(mb, pts, side_dirs, w, mat, pal_u(_STRIP_RNG[0].integers(NPAL)), hmax, rnd, v0=vrange[0], v1=vrange[1])


CROPS = {  # species: (v1 variants, slot palettes: atlas name or ('flat', rgb), strip width scale per slot)
    'corn': (['a', 'b', 'c'], ['flat:corn_Stalk', 'corn_Leaf', 'rice_Panicle'], {1: .95, 2: .4}),
    'rice': (['vegetative', 'heading', 'ripening'], ['flat:rice_Stem', 'LEAF', 'rice_Panicle'], {1: .9, 2: .4}),
    'wheat': (['ripe_a', 'ripe_b', 'green_a'], ['flat:wheat_Stem', 'wheat_Ear', 'rice_Leaf'], {1: .55, 2: .9}),
}
FLAT = {'corn_Stalk': (.38, .50, .20), 'rice_Stem': (.48, .58, .25), 'wheat_Stem_ripe': (.80, .68, .40), 'wheat_Stem_green': (.45, .55, .25)}


def crop_asset(sp, variant, i):
    seed = veg.seed_for(sp, i)
    sub = variant.split('_')[0]
    if sp == 'corn':
        plan = veg.gen_corn(seed); fn = veg.mesh_corn
    elif sp == 'rice':
        plan = veg.gen_rice(variant, seed); fn = veg.mesh_rice
    else:
        plan = veg.gen_wheat(sub, seed); fn = veg.mesh_wheat
    slots = list(CROPS[sp][1])
    if sp == 'rice':
        slots[1] = 'reed_Leaf' if variant == 'ripening' else 'rice_Leaf'
    if sp == 'wheat':
        slots[0] = f'flat:wheat_Stem_{sub}'
    _STRIP_SCALE.clear(); _STRIP_SCALE.update(CROPS[sp][2]); _STRIP_RNG[0] = np.random.default_rng(seed + 7)
    veg.strip = opaque_strip
    try:
        mb = fn(plan, 0)
    finally:
        veg.strip = _orig_strip
    return mb, slots, seed, plan


# ---------------------------------------------------------------------------
# palms: v1 plan (trunk, frond rachis paths, fold, droop) with geometric pinnate leaflets instead of the frond card
# ---------------------------------------------------------------------------
# Leaflets per frond side and width (m): botanical counts (coconut ~100-125 pinnae per side, 3.5-5 cm wide; date ~60-120,
# 2-3 cm). veg3: v2 used 48 / 36, which left crowns sparse and stick-like from altitude.
LEAFLET = {'coconut': dict(n=110, width=.042), 'date': dict(n=90, width=.026)}


def mesh_palm_opaque(plan):
    c = plan['cfg']; H = plan['H']; kind = plan['kind']
    rng = np.random.default_rng(plan['seed'] + 5)
    mb = veg.MB()
    veg.tube(mb, plan['pts'], plan['radii'], 14, 0, tile=veg.BARK_TILE['palm_' + kind], level=0, hmax=H, cap=True,
             lobe=lambda t, a, z: 1 + .03 * math.sin(9 * a) if kind == 'date' else 1)
    segs = 14; lf = LEAFLET[kind]
    for fr in plan['fronds']:
        p = fr['base'].copy(); d = fr['d'].copy()
        P = [p.copy()]
        for i in range(segs):
            d = veg.nz(d - Z * fr['droop'] * 1.6 / segs * (.4 + i / segs))
            p = p + d * fr['L'] / segs
            P.append(p.copy())
        P = np.array(P)
        T, _, _ = veg.frames(P)
        S = [veg.nz(np.cross(T[i], Z)) if abs(T[i][2]) < .98 else veg.perp(T[i]) for i in range(len(P))]
        u_r = pal_u(rng.integers(NPAL))
        ribbon(mb, P, S, [.035 * (1 - .8 * i / segs) for i in range(len(P))], 1, u_r, H, fr['rnd'], point_tip=True)
        hw = c['width'] / 2
        fold = math.radians(c['fold'] + 10 * fr['age'])
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); arc /= arc[-1]
        for j in range(lf['n']):
            t = .1 + .88 * (j + rng.uniform(.2, .8)) / lf['n']
            i = min(int(np.searchsorted(arc, t)) - 1, segs - 1); i = max(i, 0)
            f = (t - arc[i]) / max(arc[i + 1] - arc[i], 1e-6)
            q = P[i] * (1 - f) + P[i + 1] * f; Ti = veg.nz(T[i] * (1 - f) + T[i + 1] * f); side = S[i]
            upv = veg.nz(np.cross(side, Ti))
            if upv[2] < 0:
                upv = -upv
            taper = math.sin(math.pi * min(1, .1 + .9 * t)) ** .3
            ln = hw * (.35 + .65 * taper) * rng.uniform(.85, 1.1)
            u = pal_u(rng.integers(NPAL))
            for s in (-1., 1.):
                dl = veg.nz(side * s * math.cos(fold) - upv * math.sin(fold) * .8 + Ti * .45)
                Q, SS = veg.blade_path(q, dl, ln, .35, 3, rng)
                ribbon(mb, Q, SS, [lf['width'] * w for w in (.5, 1., .8, .3)], 1, u, H, fr['rnd'], v0=t, v1=t)
    fruit = c['fruit']
    for k, q in enumerate(plan['fruits']):
        veg.sphere(mb, q, fruit[0], 2, nseg=8, nring=5, rnd=(k * .31) % 1, hmax=H, squash=1.15 if kind == 'date' else 1.05)
    return mb


PALM_VARIANTS = ['coconut_a', 'coconut_b', 'coconut_c', 'date_a', 'date_b', 'coconut_young_a', 'coconut_young_b', 'date_young_a']
# Young palms (veg3; canopy trees < 13 m): same species plan with a short trunk and full-size fronds (botanical prior:
# fronds reach full length years before the trunk elongates), instead of scaling a tall palm down.
YOUNG_HEIGHT_M = {'coconut': (6., 10.), 'date': (5., 9.)}


def palm_asset(variant, i):
    kind = variant.split('_')[0]
    seed = veg.seed_for('palm', i)                       # same seeds as v1: same trunks/frond layout
    saved = veg.PALMS[kind]['height']
    if '_young_' in variant:
        veg.PALMS[kind]['height'] = YOUNG_HEIGHT_M[kind]
    try:
        plan = veg.gen_palm(kind, seed)
    finally:
        veg.PALMS[kind]['height'] = saved
    FLAT[f'palm_{kind}_Fruit'] = tuple(plan['cfg']['fruit'][3])
    return mesh_palm_opaque(plan), [f'tex:T_palm_{kind}_Bark_BaseColor.jpg', f'palm_{kind}_Frond', f'flat:palm_{kind}_Fruit'], seed, plan


# ---------------------------------------------------------------------------
# materials (Blender review only; Unreal builds its own from the slot names)
# ---------------------------------------------------------------------------
def slot_material(slot):
    if slot.startswith('tex:'):
        return veg.material('v2tex_' + Path(slot[4:]).stem, slot[4:], roughness=.8)
    if slot.startswith('flat:'):
        key = slot[5:]
        return veg.material('v2flat_' + key, color=FLAT[key], roughness=.7)
    key = 'v2pal_' + slot
    if key in veg._mat_cache:
        return veg._mat_cache[key]
    m = bpy.data.materials.new('M_' + key)
    nt = m.node_tree
    bsdf = nt.nodes['Principled BSDF']; bsdf.inputs['Roughness'].default_value = .75
    t = nt.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(str(PAL / f'T_v2pal_{slot}.png'), check_existing=True)
    t.interpolation = 'Closest'
    nt.links.new(t.outputs['Color'], bsdf.inputs['Base Color'])
    # review renders: some translucency (thin leaves)
    tr = nt.nodes.new('ShaderNodeBsdfTranslucent'); nt.links.new(t.outputs['Color'], tr.inputs['Color'])
    mix = nt.nodes.new('ShaderNodeMixShader'); mix.inputs[0].default_value = .3
    nt.links.new(bsdf.outputs[0], mix.inputs[1]); nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], nt.nodes['Material Output'].inputs['Surface'])
    m.use_backface_culling = False
    veg._mat_cache[key] = m
    return m


def dump_geometry(mb, path):
    """Triangulated geometry + per-corner UV + slot for the driver's top-view colour estimate."""
    V = np.asarray(mb.V, np.float32)
    tris, uvs, slots = [], [], []
    k = 0
    for f, m in zip(mb.F, mb.M):
        uv = mb.UV[k:k + len(f)]; k += len(f)
        for j in range(1, len(f) - 1):
            tris.append([f[0], f[j], f[j + 1]]); uvs.append([uv[0], uv[j], uv[j + 1]]); slots.append(m)
    np.savez_compressed(path, V=V, T=np.asarray(tris, np.int32), UV=np.asarray(uvs, np.float32), S=np.asarray(slots, np.int16))


def render_panel(objs, path, field_of=None):
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = 1000, 560
    veg.setup_render(SAMPLES, False, 'AgX')
    veg.world(.55, (.80, .86, .96)); veg.sun(4.0, (math.radians(45), 0, math.radians(-30)))
    g = veg.ground(); g.data.materials[0] = veg.material('ground_soil', color=(.22, .18, .13), roughness=.95)
    veg.only_visible(objs + [g])
    V = np.concatenate([veg.verts_world(o) for o in objs]); lo, hi = V.min(0), V.max(0)
    cam = veg.camera(); cam.data.type = 'PERSP'; cam.data.lens = 35
    h = hi[2] - lo[2]; w = max(hi[0] - lo[0], hi[1] - lo[1])
    if field_of:
        veg.look_at(cam, (0, -2.2, max(1.6, 1.4 * h)), (0, 2.5, min(.5, h * .5)))
    else:
        d = max(w, h) * 1.5 + .3
        veg.look_at(cam, ((lo[0] + hi[0]) / 2, -d, h * .7 + .1), ((lo[0] + hi[0]) / 2, 0, h * .45))
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def field_objects(t, obs, density, size=6.0, seed=77):
    rng = np.random.default_rng(seed)
    n = int(density * size * size)
    coll = bpy.data.collections.get('Field2') or bpy.data.collections.new('Field2')
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)
    dup = []
    for i in range(n):
        src = obs[int(rng.integers(len(obs)))]
        o = bpy.data.objects.new(f'F2_{t}_{i}', src.data)
        o.location = (rng.uniform(-size / 2, size / 2), rng.uniform(0, size), 0); o.rotation_euler = (0, 0, rng.uniform(0, 2 * math.pi))
        coll.objects.link(o); dup.append(o)
    return dup


def canopy_factor(t, obs, spacing):
    """Aggregate brightness of a closed stand seen from above relative to its blade albedo: a grey (0.5) stand on grey
    (0.5) ground, nadir orthographic, sun 45 deg + sky, divided by the bare grey ground. Captures self-shadowing and
    inter-blade occlusion, so the per-instance imagery colour can target what the stand looks like from altitude."""
    sc = bpy.context.scene
    grey = veg.material('cf_grey', color=(.5, .5, .5), roughness=.8)
    saved = {o.name: [s.material for s in o.material_slots] for o in obs}
    for o in obs:
        for s_ in o.material_slots:
            s_.link = 'OBJECT'; s_.material = grey
    rng = np.random.default_rng(5)
    dup = []
    coll = bpy.data.collections.get('CF') or bpy.data.collections.new('CF')
    if coll.name not in sc.collection.children:
        sc.collection.children.link(coll)
    n = int(4.0 / spacing)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            src = obs[int(rng.integers(len(obs)))]
            o = src.copy(); o.location = ((i + .5 + .9 * (rng.random() - .5)) * spacing, (j + .5 + .9 * (rng.random() - .5)) * spacing, 0)
            o.rotation_euler = (0, 0, rng.uniform(0, 2 * math.pi)); o.scale = (rng.uniform(.8, 1.2),) * 3
            coll.objects.link(o); dup.append(o)
    sc.render.resolution_x = sc.render.resolution_y = 160
    veg.setup_render(32, False, 'Standard')
    sc.cycles.use_denoising = False
    sc.render.image_settings.file_format = 'OPEN_EXR'
    veg.world(.55, (.80, .86, .96)); veg.sun(4.0, (math.radians(45), 0, math.radians(-30)))
    g = veg.ground(); g.data.materials[0] = grey
    cam = veg.camera(); cam.data.type = 'ORTHO'; cam.data.ortho_scale = 2.4; cam.data.clip_end = 100
    cam.location = (0, 0, 20); cam.rotation_euler = (0, 0, 0)
    vals = []
    for with_field in (True, False):
        veg.only_visible((dup if with_field else []) + [g])
        path = OUT / '_build' / f'cf_{t}_{int(with_field)}.exr'
        sc.render.filepath = str(path); bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(str(path)); px = np.asarray(im.pixels[:], np.float32).reshape(-1, 4)[:, :3]
        vals.append(float((px @ np.array([.2126, .7152, .0722], np.float32)).mean())); bpy.data.images.remove(im); path.unlink()
    sc.render.image_settings.file_format = 'PNG'; cam.data.type = 'PERSP'
    for o in dup:
        bpy.data.objects.remove(o)
    for o in obs:
        for s_, m in zip(o.material_slots, saved[o.name]):
            s_.link = 'DATA'
    return round(vals[0] / max(vals[1], 1e-6), 4)


# veg3 calibration: tints used to verify the per-type colour solve (linear RGB; olive Mediterranean field, tan prairie,
# green lawn, grey-brown tundra) - test values spanning imagery colours, not tied to one scene.
VERIFY_TINTS = [(.135, .124, .066), (.20, .17, .09), (.06, .12, .03), (.11, .095, .07)]
UPBLEND = float(arg('--upblend', '0.5'))
# Blades cast no shadows (sun or sky occlusion) in the stand measurement: the real-time renderer cannot resolve blade-scale
# shadowing/occlusion at altitude (VSM texels and Lumen probes >> blade width at 120 m), so its stand aggregate is the
# unshadowed one; Cycles with shadows is the physical (eye-level) reference. --sa-shadowed measures that instead.
SA_NOSHADOW = '--sa-shadowed' not in argv  # same blend as the UE blade master (tools/import_veg_opaque_v2.py UPBLEND)


def _cal_material(slot_mat, key):
    """Calibration copy of a slot material: palette (or flat colour) x RGB multiplier -> diffuse Principled (roughness .8,
    specular level .3 like M_VegBladeV2 Specular .3; no translucency: the UE blade master is opaque)."""
    m = bpy.data.materials.new('CAL_' + key); m.use_nodes = True; nt = m.node_tree
    bsdf = nt.nodes['Principled BSDF']; bsdf.inputs['Roughness'].default_value = .8
    try:
        bsdf.inputs['Specular IOR Level'].default_value = .3
    except KeyError:
        pass
    mul = nt.nodes.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'; mul.inputs['Factor'].default_value = 1.
    mul.name = 'cal_mul'
    src = next((n for n in slot_mat.node_tree.nodes if n.type == 'TEX_IMAGE'), None) if slot_mat and slot_mat.node_tree else None
    if src is not None:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = src.image; t.interpolation = 'Closest'
        nt.links.new(t.outputs['Color'], mul.inputs['A'])
    else:
        b = slot_mat.node_tree.nodes.get('Principled BSDF') if slot_mat and slot_mat.node_tree else None
        mul.inputs['A'].default_value = tuple(b.inputs['Base Color'].default_value) if b else (.3, .3, .2, 1)
    mul.inputs['B'].default_value = (1, 1, 1, 1)
    nt.links.new(mul.outputs['Result'], bsdf.inputs['Base Color'])
    # M_VegBladeV2 normal: normalize(lerp(facing normal, +Z, UpBlend)) (Cycles' shading normal already faces the ray)
    geo = nt.nodes.new('ShaderNodeNewGeometry')
    mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'VECTOR'; mix.inputs['Factor'].default_value = UPBLEND
    nt.links.new(geo.outputs['Normal'], mix.inputs[4]); mix.inputs[5].default_value = (0., 0., 1.)
    nrm = nt.nodes.new('ShaderNodeVectorMath'); nrm.operation = 'NORMALIZE'
    nt.links.new(mix.outputs[1], nrm.inputs[0]); nt.links.new(nrm.outputs['Vector'], bsdf.inputs['Normal'])
    return m


def stand_albedo(t, obs, spacing):
    """Per grass type, physically measured nadir aggregate of a closed stand (lattice spacing of tools/veg_canopy_v1.py,
    instance scale 0.8-1.2, Cycles sun 45 deg + sky, orthographic nadir, linear EXR):
      A[rgb] = stand on a black ground / white (albedo 1) ground alone  -> blade contribution per unit instance colour
      V      = black blades on the white ground / white ground alone    -> visible, unshadowed ground share
    Per-instance colour for an imagery tint T (ground under the stand also painted T): c = T (1 - V) / A.
    Verification: the stand rendered with that c on ground T, divided by T x white ground, for VERIFY_TINTS
    (multiple scattering between blades and ground is not linear in albedo, so this is a real check)."""
    sc = bpy.context.scene
    cal = {}
    for o in obs:
        for m0 in o.data.materials:
            if m0 and m0.name not in cal:
                cal[m0.name] = _cal_material(m0, m0.name)
    black = veg.material('cal_black', color=(0., 0., 0.), roughness=.9)
    rng = np.random.default_rng(5); dup = []
    coll = bpy.data.collections.get('SA') or bpy.data.collections.new('SA')
    if coll.name not in sc.collection.children:
        sc.collection.children.link(coll)
    n = int(4.0 / spacing)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            src = obs[int(rng.integers(len(obs)))]
            o = src.copy(); o.location = ((i + .5 + .9 * (rng.random() - .5)) * spacing, (j + .5 + .9 * (rng.random() - .5)) * spacing, 0)
            o.rotation_euler = (0, 0, rng.uniform(0, 2 * math.pi)); o.scale = (rng.uniform(.8, 1.2),) * 3
            o.visible_shadow = not SA_NOSHADOW
            coll.objects.link(o); dup.append(o)
    sc.render.resolution_x = sc.render.resolution_y = 160
    veg.setup_render(32, False, 'Standard'); sc.cycles.use_denoising = False
    sc.render.image_settings.file_format = 'OPEN_EXR'
    veg.world(.55, (.80, .86, .96)); veg.sun(4.0, (math.radians(45), 0, math.radians(-30)))
    g = veg.ground(); old_ground = g.data.materials[0]
    gmat = bpy.data.materials.new('cal_ground'); gmat.use_nodes = True
    gb = gmat.node_tree.nodes['Principled BSDF']; gb.inputs['Roughness'].default_value = 1.
    try:
        gb.inputs['Specular IOR Level'].default_value = 0.
    except KeyError:
        pass
    g.data.materials[0] = gmat
    cam = veg.camera(); cam.data.type = 'ORTHO'; cam.data.ortho_scale = 2.4; cam.data.clip_end = 100
    cam.location = (0, 0, 20); cam.rotation_euler = (0, 0, 0)

    def set_blades(mode, colour=(1., 1., 1.)):
        for m in cal.values():
            m.node_tree.nodes['cal_mul'].inputs['B'].default_value = (*colour, 1)
        for o in dup:
            for k, s_ in enumerate(o.material_slots):
                s_.link = 'OBJECT'
                base = o.data.materials[k] if k < len(o.data.materials) else None
                s_.material = black if (mode == 'black' or base is None) else cal[base.name]

    def shot(objs, ground_rgb):
        gb.inputs['Base Color'].default_value = (*ground_rgb, 1)
        veg.only_visible(objs + [g])
        path = OUT / '_build' / f'sa_{t}.exr'
        sc.render.filepath = str(path); bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(str(path)); px = np.asarray(im.pixels[:], np.float32).reshape(-1, 4)[:, :3]
        v = px.mean(0); bpy.data.images.remove(im); path.unlink()
        return v
    E = shot([], (1., 1., 1.))
    set_blades('cal'); L1 = shot(dup, (0., 0., 0.))
    set_blades('black'); L2 = shot(dup, (1., 1., 1.))
    A = L1 / E; V = float((L2 / E).mean())
    import grass_stand_v3 as gs
    # interreflection fit: renders at the linear solve and at 0.5x / 1.5x of it (spread in c and T)
    samples = []
    for T in VERIFY_TINTS:
        T = np.asarray(T); c0 = T * (1 - V) / np.maximum(A, 1e-4)
        for f in (.5, 1., 1.5):
            c = np.clip(c0 * f, .02, 30.)
            set_blades('cal', tuple(float(x) for x in c)); L = shot(dup, tuple(float(x) for x in T)) / E
            samples.append((c, T, L))
    B, C = gs.fit_interreflection(samples, A, V)
    sa = dict(A=[float(x) for x in A], V=V, B=[float(x) for x in B], C=[float(x) for x in C])
    checks = []
    for T in VERIFY_TINTS:  # verification: the model's solve, rendered
        T = np.asarray(T); c = gs.solve(T, sa)
        set_blades('cal', tuple(float(x) for x in c)); L4 = shot(dup, tuple(float(x) for x in T))
        checks.append(dict(tint=[round(float(x), 4) for x in T], colour=[round(float(x), 4) for x in c],
                           aggregate_over_tint=[round(float(x), 4) for x in L4 / (E * T)]))
    sc.render.image_settings.file_format = 'PNG'; cam.data.type = 'PERSP'; g.data.materials[0] = old_ground
    for o in dup:
        bpy.data.objects.remove(o)
    return dict(A=[round(float(x), 6) for x in A], V=round(V, 5), B=[round(float(x), 5) for x in B], C=[round(float(x), 7) for x in C],
                upblend=UPBLEND, blade_shadows=not SA_NOSHADOW, white_ground=[round(float(x), 5) for x in E], spacing_m=spacing, verify=checks)


def main():
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    veg.COLL = bpy.data.collections.new('OpaqueV2'); bpy.context.scene.collection.children.link(veg.COLL)
    (OUT / '_build').mkdir(parents=True, exist_ok=True); PANELS.mkdir(parents=True, exist_ok=True)
    records, objects = [], {}
    jobs = []
    for ti, t in enumerate(g1.TYPES):
        if not ONLY or 'grass' in ONLY or t in ONLY:
            jobs += [('grass', t, k, ti) for k in range(g1.NVAR)]
    for sp, (variants, _, _) in CROPS.items():
        if not ONLY or sp in ONLY:
            jobs += [('crop', sp, v, i) for i, v in enumerate(variants)]
    if not ONLY or 'palm' in ONLY:
        jobs += [('palm', 'palm', v, i) for i, v in enumerate(PALM_VARIANTS)]
    for kind, name, k, ti in jobs:
        if kind == 'grass':
            cfg = g1.TYPES[name]; v = 'abcde'[k]
            seed = 20261100 + 100 * ti + 7 * k            # same seeds as v1: same clump plan, opaque geometry
            plan = g1.plan_clump(name, cfg, k, seed)
            mb = mesh_grass(name, plan)
            slots = [f'grass_{name}_Leaf'] + ([f'grass_{name}_Panicle'] if cfg['pan_h'] else [])
            aid = f'gb2_{name}_{v}'; species = f'grass_{name}'
            extra = dict(type=name, density_per_m2=cfg['density'], v1_asset=f'grass_{name}_{v}', blade=BLADES[name])
        elif kind == 'palm':
            mb, slots, seed, plan = palm_asset(k, ti)
            aid = f'pl2_palm_{k}'; species = 'palm'
            extra = dict(variant=k, v1_asset=f'palm_{k}', crown_diameter_m=None)
        else:
            mb, slots, seed, plan = crop_asset(name, k, ti)
            aid = f'cp2_{name}_{k}'; species = name
            extra = dict(variant=k, v1_asset=f'{name}_{k}')
        if mb.tris > (MAX_PALM_TRIS if kind == 'palm' else MAX_TRIS):
            raise AssertionError(f'{aid}: {mb.tris} tris > {MAX_TRIS}')
        mats = [slot_material(s) for s in slots]
        ob = veg.to_object(mb, f'SM_{aid}', mats)
        vv = veg.verts_world(ob)
        f = veg.export_fbx(ob, OUT / species / f'{aid}.fbx')
        dump_geometry(mb, OUT / '_build' / f'{aid}.npz')
        rec = dict(asset_id=aid, species=species, seed=seed, tris=veg.tri_count(ob), vertices=len(ob.data.vertices),
                   height_m=round(float(vv[:, 2].max()), 3), footprint_diameter_m=round(float(max(np.ptp(vv[:, 0]), np.ptp(vv[:, 1]))), 3),
                   slots=slots, material_slots=[m.name for m in mats], file=f, flat_colors_lin={x[5:]: list(FLAT[x[5:]]) for x in slots if x.startswith('flat:')}, geometry=f'data/assets/vegetation_opaque_v2/_build/{aid}.npz', **extra)
        records.append(rec); objects[aid] = ob
        ob.hide_render = True
        print('TT_V2', aid, rec['tris'], rec['height_m'], flush=True)
    bf = OUT / '_build/opaque_v2_assets.json'
    allr = records
    if ONLY and bf.exists():
        new = {r['asset_id']: r for r in records}
        allr = [new.pop(r['asset_id'], r) for r in json.loads(bf.read_text(encoding='utf-8'))['assets']] + list(new.values())
    bf.write_text(json.dumps(dict(generated_utc=datetime.now(timezone.utc).isoformat(), blender=bpy.app.version_string, assets=allr,
                                  seconds=round(time.time() - t0, 1)), indent=1), encoding='utf-8')
    if '--canopy-factor' in argv:  # grass: stand brightness factor per type (lattice spacing from tools/veg_canopy_v1.py)
        import veg_canopy_v1 as vc
        cf = {}
        for sp in sorted({r['species'] for r in records if r['species'].startswith('grass_')}):
            obs = [objects[r['asset_id']] for r in records if r['species'] == sp]
            cf[sp] = canopy_factor(sp, obs, vc.GRASS_LOD[sp[6:]]['spacing'])
            print('TT_V2_CF', sp, cf[sp], flush=True)
        cfp = OUT / '_build/canopy_factor_v2.json'
        old = json.loads(cfp.read_text()) if cfp.exists() else {}
        cfp.write_text(json.dumps({**old, **cf}, indent=1))
    if '--stand-albedo' in argv:  # veg3: physically measured per-type stand aggregate (replaces the canopy_factor exponent)
        import veg_canopy_v1 as vc
        sa = {}
        for sp in sorted({r['species'] for r in records if r['species'].startswith('grass_')}):
            obs = [objects[r['asset_id']] for r in records if r['species'] == sp]
            sa[sp] = stand_albedo(sp, obs, vc.GRASS_LOD[sp[6:]]['spacing'])
            print('TT_V2_SA', sp, json.dumps(sa[sp]), flush=True)
        sap = OUT / '_build/stand_albedo_v2.json'
        old = json.loads(sap.read_text()) if sap.exists() else {}
        sap.write_text(json.dumps({**old, **sa}, indent=1))
    if DO_RENDER:
        groups = {}
        for r in records:
            groups.setdefault(r['species'], []).append(r)
        for sp, rs in groups.items():
            obs = [objects[r['asset_id']] for r in rs]
            for o in obs:
                o.hide_render = False
            ob = obs[min(2, len(obs) - 1)]
            ob.location = (0, 0, 0)
            render_panel([ob], PANELS / f'{sp}_closeup.png')
            dens = rs[0].get('density_per_m2') or {'corn': 7., 'rice': 20., 'wheat': 12., 'palm': .006}.get(sp, 5.)
            dup = field_objects(sp, obs, dens, size=6.0 if sp != 'palm' else 60.)
            render_panel(dup, PANELS / f'{sp}_field.png', field_of=sp != 'palm')
            for o in dup:
                bpy.data.objects.remove(o)
            for o in obs:
                o.hide_render = True
            print('TT_V2_PANEL', sp, flush=True)
    print('TT_V2_DONE', len(records), round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
