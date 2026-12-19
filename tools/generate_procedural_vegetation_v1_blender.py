"""Procedurally generate scatter vegetation v1 (trees, palms, mangrove, reeds, vines, crops, hay).

Run headless (no UI, CPU Cycles only):
  "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup --disable-autoexec
      --python-exit-code 1 -P tools/generate_procedural_vegetation_v1_blender.py -- [--only birch,oak] [--no-impostor]
      [--no-render] [--samples 48]
Normally driven by tools/run_procedural_vegetation_v1.py.

Geometry is original (seeded parametric branching model in the spirit of EZ-Tree / Weber-Penn, written
from scratch here; no third-party code). Textures come from tools/build_vegetation_textures_v1.py (CC0).
Units metres, +Z up, pivot at the base (ground contact at z=0). FBX export: -Y forward / Z up (project
convention), textures referenced with relative paths (../textures).

Vertex colour 'Col' (corner, byte): R = crown ambient occlusion proxy (1 = exposed), G = normalised height
in the asset, B = per-element random (wind phase), A = hierarchy level (0 trunk .. 1 leaf/card).
"""
import bpy
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/assets/vegetation_procedural_v1'
TEX = OUT / 'textures'
IMP = TEX / 'impostors'
PANELS = ROOT / 'reports/screenshots/progress/procedural_vegetation_v1_panels'
GENERATOR = 'tools/generate_procedural_vegetation_v1_blender.py'
Z = np.array([0., 0., 1.])

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default
ONLY = set(arg('--only', '').split(',')) - {''}
DO_IMPOSTOR = '--no-impostor' not in argv
DO_RENDER = '--no-render' not in argv
SAMPLES = int(arg('--samples', '48'))


# ---------------------------------------------------------------------------
# math helpers
# ---------------------------------------------------------------------------
def nz(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def perp(v):
    a = Z if abs(v[2]) < .9 else np.array([1., 0, 0])
    return nz(np.cross(v, a))


def rodrigues(v, axis, ang):
    axis = nz(axis)
    return v * math.cos(ang) + np.cross(axis, v) * math.sin(ang) + axis * np.dot(axis, v) * (1 - math.cos(ang))


def frames(pts):
    """Parallel-transport frames along a polyline: tangents T, normals N, binormals B."""
    n = len(pts)
    T = np.zeros((n, 3))
    for i in range(n):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
        T[i] = nz(b - a)
    N = np.zeros((n, 3)); N[0] = perp(T[0])
    for i in range(1, n):
        ax = np.cross(T[i - 1], T[i]); s = np.linalg.norm(ax)
        N[i] = rodrigues(N[i - 1], ax, math.asin(min(1., s))) if s > 1e-8 else N[i - 1]
        N[i] = nz(N[i] - T[i] * np.dot(N[i], T[i]))
    B = np.cross(T, N)
    return T, N, B


# ---------------------------------------------------------------------------
# mesh builder
# ---------------------------------------------------------------------------
class MB:
    def __init__(self):
        self.V, self.VN, self.VC, self.F, self.UV, self.M = [], [], [], [], [], []

    def v(self, p, n, c):
        self.V.append(tuple(map(float, p))); self.VN.append(tuple(map(float, nz(np.asarray(n, float))))); self.VC.append(tuple(c))
        return len(self.V) - 1

    def f(self, idx, uvs, mat):
        self.F.append(list(idx)); self.UV.extend(uvs); self.M.append(mat)

    @property
    def tris(self):
        return sum(len(f) - 2 for f in self.F)

    def extend(self, other):
        off = len(self.V)
        self.V += other.V; self.VN += other.VN; self.VC += other.VC
        self.F += [[i + off for i in f] for f in other.F]; self.UV += other.UV; self.M += other.M


COLL = None


def fix_winding(mb):
    """Make every face's winding agree with its (custom) vertex normals; Cycles shades back faces black otherwise."""
    V = np.asarray(mb.V); VN = np.asarray(mb.VN)
    uv_off = 0
    for fi, f in enumerate(mb.F):
        k = len(f)
        p = V[f]
        gn = np.cross(p[1] - p[0], p[2] - p[0])
        if k == 4:
            gn = gn + np.cross(p[2] - p[0], p[3] - p[0])
        if np.dot(gn, VN[f].sum(0)) < 0:
            mb.F[fi] = f[::-1]
            mb.UV[uv_off:uv_off + k] = mb.UV[uv_off:uv_off + k][::-1]
        uv_off += k


def to_object(mb, name, mats):
    fix_winding(mb)
    me = bpy.data.meshes.new(name)
    me.from_pydata(mb.V, [], mb.F)
    uvl = me.uv_layers.new(name='UVMap')
    uvl.data.foreach_set('uv', np.asarray(mb.UV, np.float32).ravel())
    loops_vi = np.fromiter((i for f in mb.F for i in f), np.int64)
    col = me.color_attributes.new('Col', 'BYTE_COLOR', 'CORNER')
    col.data.foreach_set('color', np.asarray(mb.VC, np.float32)[loops_vi].ravel())
    me.polygons.foreach_set('material_index', np.asarray(mb.M, np.int32))
    for m in mats:
        me.materials.append(m)
    me.shade_smooth()
    me.normals_split_custom_set_from_vertices(mb.VN)
    me.update()
    ob = bpy.data.objects.new(name, me)
    COLL.objects.link(ob)
    return ob


# ---------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------
def tube(mb, pts, radii, nrad, mat, tile=(1., 1.), level=0., hmax=1., rnd=0., lobe=None, cap=True, ao=1.0, ucount=None):
    pts = np.asarray(pts, float); n = len(pts)
    T, N, B = frames(pts)
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    utiles = ucount or max(1, round(2 * math.pi * radii[0] / tile[0]))
    rings = []
    for i in range(n):
        ring = []
        for j in range(nrad + 1):
            a = 2 * math.pi * j / nrad
            d = math.cos(a) * N[i] + math.sin(a) * B[i]
            r = radii[i] * (lobe(i / max(n - 1, 1), a, pts[i][2]) if lobe else 1.)
            p = pts[i] + d * r
            ring.append(mb.v(p, d, (ao, min(1, p[2] / hmax), rnd, level)))
        rings.append(ring)
    for i in range(n - 1):
        for j in range(nrad):
            a, b, c, d = rings[i][j], rings[i][j + 1], rings[i + 1][j + 1], rings[i + 1][j]
            u0, u1 = j / nrad * utiles, (j + 1) / nrad * utiles
            v0, v1 = arc[i] / tile[1], arc[i + 1] / tile[1]
            mb.f([a, b, c, d], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], mat)
    if cap:
        tip = pts[-1] + T[-1] * radii[-1] * 1.5
        t = mb.v(tip, T[-1], (ao, min(1, tip[2] / hmax), rnd, level))
        vt = (arc[-1] + radii[-1]) / tile[1]
        for j in range(nrad):
            mb.f([rings[-1][j], rings[-1][j + 1], t], [(j / nrad * utiles, arc[-1] / tile[1]), ((j + 1) / nrad * utiles, arc[-1] / tile[1]), ((j + .5) / nrad * utiles, vt)], mat)


def sphere(mb, c, r, mat, nseg=8, nring=5, rnd=0., hmax=1., squash=1.):
    rows = []
    for i in range(nring + 1):
        th = math.pi * i / nring
        row = []
        for j in range(nseg if 0 < i < nring else 1):
            ph = 2 * math.pi * j / nseg
            d = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
            p = np.asarray(c) + d * r * np.array([1, 1, squash])
            row.append(mb.v(p, d, (1., min(1, p[2] / hmax), rnd, 1.)))
        rows.append(row)
    for i in range(nring):
        a, b = rows[i], rows[i + 1]
        for j in range(nseg):
            if len(a) == 1:
                mb.f([a[0], b[j], b[(j + 1) % nseg]], [(.5, .5)] * 3, mat)
            elif len(b) == 1:
                mb.f([a[j], b[0], a[(j + 1) % nseg]], [(.5, .5)] * 3, mat)
            else:
                mb.f([a[j], b[j], b[(j + 1) % nseg], a[(j + 1) % nseg]], [(.5, .5)] * 4, mat)


def card(mb, p, up, nrm, size, mat, crown, rnd, curl=.10, droop=.12, uv=(0, 0, 1, 1), width=None, rows=3):
    """Leaf cluster card: base centre at p, extends along `up`; bent (cupped + gravity droop)."""
    w = width or size
    right = nz(np.cross(up, nrm)); nrm = nz(np.cross(right, up))
    c, rad = crown
    idx_rows = []
    for k in range(rows):
        v = k / (rows - 1)
        cen = p + up * size * v + nrm * size * curl * math.sin(math.pi * v) - Z * size * droop * v * v
        row = []
        for s in (-.5, .5):
            q = cen + right * w * s
            rel = (q - c) / rad
            outward = nz(rel) if np.linalg.norm(rel) > 1e-6 else Z
            fn = nrm if np.dot(nrm, outward) >= 0 else -nrm
            nn = nz(.35 * fn + .65 * outward)
            ao = float(np.clip(.35 + .65 * np.linalg.norm(rel), .35, 1))
            row.append(mb.v(q, nn, (ao, 0., rnd, 1.)))
        idx_rows.append(row)
    u0, v0, u1, v1 = uv
    for k in range(rows - 1):
        a0, a1 = v0 + (v1 - v0) * k / (rows - 1), v0 + (v1 - v0) * (k + 1) / (rows - 1)
        r0, r1 = idx_rows[k], idx_rows[k + 1]
        mb.f([r0[0], r0[1], r1[1], r1[0]], [(u0, a0), (u1, a0), (u1, a1), (u0, a1)], mat)


def strip(mb, pts, widths, side_dirs, mat, uv_cols=(0, 1), fold=0., normals_up=None, rnd=0., hmax=1., level=1., vrange=(0, 1)):
    """Ribbon along pts. side_dirs: per-point lateral unit vectors. fold>0 raises the midrib (V-fold, 3 columns)."""
    pts = np.asarray(pts, float); n = len(pts)
    cols = 3 if fold else 2
    rows = []
    for i in range(n):
        sd = side_dirs[i]
        t = nz(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)])
        up = nz(np.cross(sd, t)) if normals_up is None else normals_up[i]
        if up[2] < 0 and normals_up is None:
            up = -up
        row = []
        for k in range(cols):
            s = -1 + 2 * k / (cols - 1)
            q = pts[i] + sd * s * widths[i] / 2
            if fold and k == 1:
                q = q + up * widths[i] * fold
            nn = nz(up + sd * s * .35)
            row.append(mb.v(q, nn, (1., min(1, q[2] / hmax), rnd, level)))
        rows.append(row)
    u0, u1 = uv_cols
    for i in range(n - 1):
        va, vb = vrange[0] + (vrange[1] - vrange[0]) * i / (n - 1), vrange[0] + (vrange[1] - vrange[0]) * (i + 1) / (n - 1)
        for k in range(cols - 1):
            ua, ub = u0 + (u1 - u0) * k / (cols - 1), u0 + (u1 - u0) * (k + 1) / (cols - 1)
            mb.f([rows[i][k], rows[i][k + 1], rows[i + 1][k + 1], rows[i + 1][k]], [(ua, va), (ub, va), (ub, vb), (ua, vb)], mat)


def resample(pts, radii, stride):
    if stride <= 1 or len(pts) <= 3:
        return pts, radii
    idx = list(range(0, len(pts), stride))
    if idx[-1] != len(pts) - 1:
        idx.append(len(pts) - 1)
    return [pts[i] for i in idx], [radii[i] for i in idx]


# ---------------------------------------------------------------------------
# materials
# ---------------------------------------------------------------------------
_img_cache, _mat_cache = {}, {}


def img(name, noncolor=False):
    path = TEX / name
    if not path.exists():
        path = IMP / name
    key = str(path)
    if key not in _img_cache:
        im = bpy.data.images.load(str(path), check_existing=True)
        if noncolor:
            im.colorspace_settings.name = 'Non-Color'
        _img_cache[key] = im
    return _img_cache[key]


def material(key, base=None, normal=None, rough=None, alpha=False, color=(.5, .5, .5), roughness=.7, sheen=0., subsurface=0.):
    if key in _mat_cache:
        return _mat_cache[key]
    m = bpy.data.materials.new('M_' + key)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    bsdf = nt.nodes['Principled BSDF']
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Base Color'].default_value = (*color, 1)
    if base:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = img(base); t.location = (-500, 300)
        nt.links.new(t.outputs['Color'], bsdf.inputs['Base Color'])
        if alpha:
            nt.links.new(t.outputs['Alpha'], bsdf.inputs['Alpha'])
            t.image.alpha_mode = 'STRAIGHT'
    if normal:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = img(normal, True); t.location = (-800, -200)
        nm = nt.nodes.new('ShaderNodeNormalMap'); nm.location = (-300, -200)
        nt.links.new(t.outputs['Color'], nm.inputs['Color']); nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])
    if rough:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = img(rough, True); t.location = (-500, 0)
        nt.links.new(t.outputs['Color'], bsdf.inputs['Roughness'])
    if subsurface and 'Transmission Weight' in bsdf.inputs:
        pass
    if alpha:
        for nm in ('Specular IOR Level', 'Specular'):
            if nm in bsdf.inputs:
                bsdf.inputs[nm].default_value = .2
                break
        try:
            m.surface_render_method = 'DITHERED'
        except Exception:
            pass
    m.use_backface_culling = False
    _mat_cache[key] = m
    return m


_TRANSLUCENT = []


def render_translucency(on):
    """Render-only: mix a Translucent BSDF into alpha foliage materials (FBX export keeps plain Principled)."""
    for key, m in _mat_cache.items():
        if not any(n.type == 'TEX_IMAGE' and n.image and n.image.alpha_mode == 'STRAIGHT' for n in m.node_tree.nodes) or 'Impostor' in key:
            continue
        nt = m.node_tree; out = nt.nodes['Material Output']; bsdf = nt.nodes['Principled BSDF']
        if on and 'TT_mix' not in nt.nodes:
            tex = [n for n in nt.nodes if n.type == 'TEX_IMAGE' and n.image.alpha_mode == 'STRAIGHT'][0]
            tr = nt.nodes.new('ShaderNodeBsdfTranslucent'); tr.name = 'TT_tr'
            mix = nt.nodes.new('ShaderNodeMixShader'); mix.name = 'TT_mix'; mix.inputs[0].default_value = .3
            tp = nt.nodes.new('ShaderNodeBsdfTransparent'); tp.name = 'TT_tp'
            mix2 = nt.nodes.new('ShaderNodeMixShader'); mix2.name = 'TT_mix2'
            nt.links.new(tex.outputs['Color'], tr.inputs['Color'])
            nt.links.new(bsdf.outputs[0], mix.inputs[1]); nt.links.new(tr.outputs[0], mix.inputs[2])
            nt.links.new(tex.outputs['Alpha'], mix2.inputs[0]); nt.links.new(tp.outputs[0], mix2.inputs[1]); nt.links.new(mix.outputs[0], mix2.inputs[2])
            nt.links.new(mix2.outputs[0], out.inputs['Surface'])
        elif not on and 'TT_mix' in nt.nodes:
            for nm in ('TT_tr', 'TT_mix', 'TT_tp', 'TT_mix2'):
                nt.nodes.remove(nt.nodes[nm])
            nt.links.new(bsdf.outputs[0], out.inputs['Surface'])


def bark_mat(sp):
    if sp == 'birch':
        return material('birch_Bark', 'T_birch_Bark_BaseColor.png', 'T_birch_Bark_Normal_GL.png', 'T_birch_Bark_Roughness.png')
    return material(f'{sp}_Bark', f'T_{sp}_Bark_BaseColor.jpg', f'T_{sp}_Bark_Normal_GL.jpg', f'T_{sp}_Bark_Roughness.jpg')


def leaf_mat(sp):
    return material(f'{sp}_Leaf', f'T_{sp}_LeafCard_BaseColor.png', f'T_{sp}_LeafCard_Normal_GL.png', alpha=True, roughness=.55)


def atlas_mat(key, stem, roughness=.6):
    return material(key, f'T_{stem}_BaseColor.png', f'T_{stem}_Normal_GL.png', alpha=True, roughness=roughness)


BARK_TILE = {'birch': (1.0, 2.0), 'oak': (1.0, 1.0), 'apple': (1.0, 1.0), 'acacia': (2.15, 2.15), 'olive': (1.0, 2.0),
             'palm_coconut': (1.3, 1.3), 'palm_date': (1.86, 1.86), 'mangrove': (1.8, 1.8), 'grape': (1.0, 1.0)}


# ---------------------------------------------------------------------------
# parametric branching trees
# ---------------------------------------------------------------------------
class Branch:
    def __init__(self, pts, radii, level, length):
        self.pts, self.radii, self.level, self.length = [np.asarray(p) for p in pts], radii, level, length
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.asarray(pts), axis=0), axis=1))])
        self.arc = arc / max(arc[-1], 1e-9)

    def sample(self, t):
        i = int(np.clip(np.searchsorted(self.arc, t) - 1, 0, len(self.pts) - 2))
        f = (t - self.arc[i]) / max(self.arc[i + 1] - self.arc[i], 1e-9)
        p = self.pts[i] * (1 - f) + self.pts[i + 1] * f
        r = self.radii[i] * (1 - f) + self.radii[i + 1] * f
        return p, nz(self.pts[i + 1] - self.pts[i]), r


def env_fn(kind):
    return {
        'ovate': lambda u: .35 + .65 * math.sin(math.pi * (.3 + .7 * u)),
        'round': lambda u: .3 + .7 * math.sin(math.pi * (.15 + .85 * u)) ** .8,
        'spread': lambda u: 1 - .45 * u,
        'flat': lambda u: .7 + .3 * math.sin(math.pi * (.2 + .8 * u)),
        'uniform': lambda u: 1.0,
        'taper': lambda u: 1 - .6 * u,
    }[kind]


def gen_tree(cfg, seed):
    rng = np.random.default_rng(seed)
    H = rng.uniform(*cfg['height'])
    levels = cfg['levels']
    branches = []

    def grow(p0, d0, L, r0, level):
        lv = levels[level]
        segs = lv['segs']
        pts = [np.asarray(p0, float)]; d = nz(np.asarray(d0, float))
        for i in range(segs):
            d = nz(d + rng.normal(0, lv['gnarl'], 3))
            d = nz(d + Z * (lv['trop'] + lv.get('trop_tip', 0) * i / segs))
            if lv.get('flatten'):
                d = nz(d * np.array([1, 1, 1 - lv['flatten']]))
            if cfg.get('ceiling') and pts[-1][2] > cfg['ceiling'] * H:
                d = nz(d + Z * -(.6 * (pts[-1][2] / H - cfg['ceiling']) + .05))
            pts.append(pts[-1] + d * L / segs)
        tip = max(lv.get('tip', .25) * r0, cfg.get('min_r', .004))
        radii = [r0 + (tip - r0) * (i / segs) ** lv.get('taper_exp', 1.) for i in range(segs + 1)]
        b = Branch(pts, radii, level, L)
        branches.append(b)
        if level + 1 >= len(levels):
            return
        cl = levels[level + 1]
        n = int(rng.integers(cl['count'][0], cl['count'][1] + 1))
        az = rng.uniform(0, 2 * math.pi)
        env = env_fn(cl.get('env', 'uniform'))
        for c in range(n):
            t = cl['start'] + (cl.get('end', 1.) - cl['start']) * (c + rng.uniform(.15, .85)) / n
            az += math.radians(cl.get('phyllo', 137.5)) + rng.uniform(-.35, .35)
            p, dp, rp = b.sample(t)
            Nn = perp(dp); Bn = np.cross(dp, Nn)
            radial = math.cos(az) * Nn + math.sin(az) * Bn
            ang = math.radians(cl['angle'] + rng.uniform(-cl.get('angle_jit', 10), cl.get('angle_jit', 10)))
            dc = math.cos(ang) * dp + math.sin(ang) * radial
            u = (t - cl['start']) / max(cl.get('end', 1.) - cl['start'], 1e-6)
            Lc = L * cl['len'] * env(u) * rng.uniform(.8, 1.2)
            rc = min(rp * cl['rad'], rp * .85)
            if Lc > .05:
                grow(p, dc, Lc, rc, level + 1)

    tr = cfg['trunk']
    ntr = int(rng.integers(tr.get('n', [1, 1])[0], tr.get('n', [1, 1])[1] + 1))
    for k in range(ntr):
        az = 2 * math.pi * k / ntr + rng.uniform(-.4, .4)
        tilt = math.radians(tr.get('tilt', 0) + rng.uniform(-tr.get('tilt_jit', 3), tr.get('tilt_jit', 3))) if ntr > 1 else math.radians(rng.uniform(0, tr.get('lean', 3)))
        d0 = np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)])
        origin = np.array([math.cos(az), math.sin(az), 0]) * tr.get('spread', 0) * (ntr > 1)
        grow(origin, d0, H * tr['len'] * rng.uniform(.92, 1.08), H * tr['r'] / math.sqrt(ntr) * rng.uniform(.9, 1.1), 0)

    # rescale skeleton to the sampled target height (leaf cards keep their real size)
    zmax = max(p[2] for b in branches for p in b.pts)
    s = (H - cfg['leaf']['card'] * .35) / zmax
    for b in branches:
        b.pts = [p * s for p in b.pts]; b.radii = [r * s for r in b.radii]; b.length *= s

    # leaf cards
    lf = cfg['leaf']
    cards = []
    maxlev = len(levels) - 1
    for b in branches:
        if b.level not in lf['levels']:
            continue
        dens = lf['density'] * (lf.get('parent_factor', .5) if b.level < maxlev else 1.)
        n = rng.poisson(max(dens * b.length, .5))
        ts = list(rng.uniform(lf.get('t0', .25), 1., n)) + ([1.] if b.level == maxlev else [])
        for t in ts:
            p, d, r = b.sample(min(t, .999))
            if lf.get('mode') == 'horizontal':
                nrm = nz(Z + rng.normal(0, .3, 3))
                out = nz(np.array([p[0], p[1], 0]) + rng.normal(0, .5, 3) + d * .8)
                up = nz(out - nrm * np.dot(out, nrm))
            else:
                out = perp(d); out = rodrigues(out, d, rng.uniform(0, 2 * math.pi))
                up = nz(d * lf.get('along', .6) + out + Z * lf.get('up', .2) + rng.normal(0, .3, 3)) if t < 1 else nz(d + rng.normal(0, .2, 3))
                rv = nz(rng.normal(0, 1, 3))
                nrm = nz(np.cross(nz(np.cross(up, rv)), up))
            cards.append(dict(p=p, up=up, n=nrm, size=lf['card'] * rng.uniform(.85, 1.15), key=rng.random(), rnd=rng.random()))
    return dict(H=H, branches=branches, cards=cards, rng=rng, seed=seed)


LOD_TREE = {0: dict(stride=1, rad=1.0, drop_levels=0, keep=1.0, scale=1.0, fruit=1.0),
            1: dict(stride=2, rad=.6, drop_levels=0, keep=.45, scale=1.45, fruit=.5),
            2: dict(stride=3, rad=.4, drop_levels=1, keep=.16, scale=2.3, fruit=0.)}


def crown_of(cards):
    P = np.array([c['p'] for c in cards]) if cards else np.zeros((1, 3))
    lo, hi = P.min(0), P.max(0)
    return (lo + hi) / 2, np.maximum((hi - lo) / 2, .3)


def mesh_tree(plan, cfg, sp, lod, budget=60000):
    L = LOD_TREE[lod]
    mb = MB()
    H = plan['H']
    maxlev = len(cfg['levels']) - 1
    tile = BARK_TILE[sp]
    for bi, b in enumerate(plan['branches']):
        if L['drop_levels'] and b.level > maxlev - L['drop_levels'] and maxlev >= 2:
            continue
        pts, radii = resample(b.pts, b.radii, L['stride'] if b.level else max(1, L['stride'] - 1))
        nr = max(3, int(round(cfg['levels'][b.level]['radial'] * L['rad'])))
        if b.level == 0:
            nr = max(5, nr)
        lobe = cfg.get('lobe') if b.level == 0 else None
        tube(mb, pts, radii, nr, 0, tile=tile, level=b.level / (maxlev + 1), hmax=H, rnd=(bi * .618) % 1, lobe=lobe)
    for e in plan.get('extras', []):
        e(mb, lod)
    cards = [c for c in plan['cards'] if c['key'] < L['keep']]
    room = (budget - 1500 - mb.tris) // 4
    if lod == 0 and len(cards) > room:
        cards = sorted(cards, key=lambda c: c['key'])[:max(room, 0)]
    crown = crown_of(plan['cards'])
    for c in cards:
        card(mb, c['p'], c['up'], c['n'], c['size'] * L['scale'], 1, crown, c['rnd'], droop=cfg['leaf'].get('droop', .12))
    if 'fruit' in cfg and L['fruit'] > 0:
        rng = np.random.default_rng(plan['seed'] + 7)
        fc = cfg['fruit']
        pool = [c for c in plan['cards']]
        nf = int(fc['count'] * L['fruit'])
        for k in range(nf):
            c = pool[int(rng.integers(len(pool)))]
            q = c['p'] + c['up'] * c['size'] * .3 - Z * fc['r'] * 1.3
            sphere(mb, q, fc['r'] * rng.uniform(.85, 1.1), 2, nseg=7 if lod == 0 else 5, nring=5 if lod == 0 else 3, rnd=rng.random(), hmax=H, squash=.92)
    return mb, len(cards)


TREES = {
    'birch': dict(height=(12, 20), trunk=dict(len=.97, r=.0085, lean=3), min_r=.004,
                  lobe=lambda t, a, z: 1 + .35 * math.exp(-z / .5) + .02 * math.sin(5 * a + 3 * t),
                  levels=[dict(segs=26, gnarl=.025, trop=.02, radial=12, tip=.06, taper_exp=.9),
                          dict(count=(34, 44), start=.24, angle=55, angle_jit=12, len=.28, rad=.42, segs=9, gnarl=.07, trop=.06, trop_tip=-.08, radial=6, env='ovate', tip=.2),
                          dict(count=(8, 11), start=.12, angle=42, len=.42, rad=.55, segs=6, gnarl=.10, trop=-.10, trop_tip=-.12, radial=3, env='taper', tip=.3)],
                  leaf=dict(levels=[1, 2], density=7.5, card=.50, t0=.15, along=.9, up=-.15, droop=.25, parent_factor=.35)),
    'oak': dict(height=(15, 25), trunk=dict(len=.55, r=.022, lean=4), min_r=.005,
                lobe=lambda t, a, z: 1 + .55 * math.exp(-z / .7) * (1 + .4 * math.sin(6 * a)) + .04 * math.sin(3 * a + 11 * t),
                levels=[dict(segs=12, gnarl=.06, trop=.02, radial=14, tip=.35, taper_exp=.8),
                        dict(count=(7, 9), start=.38, angle=52, angle_jit=16, len=.85, rad=.62, segs=12, gnarl=.13, trop=.03, radial=8, env='spread', tip=.18),
                        dict(count=(8, 11), start=.15, angle=48, len=.46, rad=.5, segs=7, gnarl=.17, trop=.02, radial=5, env='taper', tip=.25),
                        dict(count=(5, 7), start=.2, angle=48, len=.42, rad=.55, segs=4, gnarl=.2, trop=.0, radial=3, env='uniform', tip=.3)],
                leaf=dict(levels=[2, 3], density=10, card=.80, t0=.2, along=.5, up=.25, parent_factor=.3)),
    'apple': dict(height=(3, 5), trunk=dict(len=.24, r=.03, lean=6), min_r=.004,
                  lobe=lambda t, a, z: 1 + .25 * math.exp(-z / .25) + .05 * math.sin(4 * a + 9 * t),
                  levels=[dict(segs=6, gnarl=.05, trop=.0, radial=10, tip=.6),
                          dict(count=(4, 5), start=.75, angle=50, angle_jit=10, len=2.6, rad=.72, segs=9, gnarl=.12, trop=.07, radial=7, env='uniform', tip=.18),
                          dict(count=(7, 9), start=.12, angle=52, len=.42, rad=.5, segs=5, gnarl=.18, trop=.05, radial=4, env='taper', tip=.3),
                          dict(count=(4, 6), start=.2, angle=50, len=.45, rad=.55, segs=3, gnarl=.2, trop=-.02, radial=3, env='uniform', tip=.4)],
                  leaf=dict(levels=[2, 3], density=9, card=.50, t0=.15, along=.5, up=.2, parent_factor=.4),
                  fruit=dict(count=55, r=.038)),
    'acacia': dict(height=(5, 10), trunk=dict(len=.32, r=.028, lean=10), min_r=.004, ceiling=.86,
                   lobe=lambda t, a, z: 1 + .2 * math.exp(-z / .3) + .05 * math.sin(3 * a + 7 * t),
                   levels=[dict(segs=8, gnarl=.07, trop=.0, radial=10, tip=.55),
                           dict(count=(3, 5), start=.82, angle=42, angle_jit=12, len=2.6, rad=.7, segs=10, gnarl=.09, trop=.02, trop_tip=-.05, radial=7, env='uniform', tip=.25),
                           dict(count=(8, 10), start=.3, angle=62, len=.55, rad=.5, segs=6, gnarl=.12, trop=.0, flatten=.35, radial=4, env='flat', tip=.3),
                           dict(count=(5, 7), start=.2, angle=58, len=.5, rad=.5, segs=3, gnarl=.15, trop=.02, flatten=.5, radial=3, env='uniform', tip=.4)],
                   leaf=dict(levels=[2, 3], density=7, card=.45, t0=.2, mode='horizontal', droop=.04, parent_factor=.3)),
    'olive': dict(height=(4, 8), trunk=dict(len=.36, r=.045, n=[1, 3], tilt=16, tilt_jit=7, spread=.12, lean=8), min_r=.004,
                  lobe=lambda t, a, z: 1 + .35 * math.exp(-z / .4) + .18 * math.sin(3 * a + 9 * t) + .1 * math.sin(7 * a - 5 * t),
                  levels=[dict(segs=10, gnarl=.12, trop=.0, radial=12, tip=.45, taper_exp=.7),
                          dict(count=(5, 7), start=.55, angle=42, angle_jit=14, len=1.25, rad=.62, segs=9, gnarl=.17, trop=.05, radial=7, env='spread', tip=.2),
                          dict(count=(8, 10), start=.15, angle=46, len=.46, rad=.5, segs=5, gnarl=.2, trop=.02, radial=4, env='taper', tip=.3),
                          dict(count=(5, 7), start=.2, angle=50, len=.42, rad=.5, segs=3, gnarl=.2, trop=-.04, radial=3, env='uniform', tip=.4)],
                  leaf=dict(levels=[2, 3], density=10, card=.45, t0=.15, along=.6, up=.1, droop=.18, parent_factor=.4)),
    'mangrove': dict(height=(3, 8), trunk=dict(len=.42, r=.022, lean=6), min_r=.004,
                     levels=[dict(segs=9, gnarl=.07, trop=.0, radial=10, tip=.4),
                             dict(count=(5, 7), start=.45, angle=50, angle_jit=12, len=1.05, rad=.55, segs=8, gnarl=.12, trop=.04, radial=6, env='spread', tip=.2),
                             dict(count=(7, 9), start=.2, angle=46, len=.45, rad=.5, segs=5, gnarl=.15, trop=.02, radial=4, env='taper', tip=.3),
                             dict(count=(4, 6), start=.2, angle=50, len=.42, rad=.5, segs=3, gnarl=.18, trop=.02, radial=3, env='uniform', tip=.4)],
                     leaf=dict(levels=[2, 3], density=7, card=.55, t0=.25, along=.4, up=.45, droop=.08, parent_factor=.4)),
}


def mangrove_roots(plan, cfg):
    rng = np.random.default_rng(plan['seed'] + 99)
    trunk = plan['branches'][0]
    H = plan['H']
    roots = []
    nroot = int(rng.integers(10, 16))
    for k in range(nroot):
        az = 2 * math.pi * k / nroot + rng.uniform(-.3, .3)
        out = np.array([math.cos(az), math.sin(az), 0])
        t = rng.uniform(.08, .45)
        p0, _, r0 = trunk.sample(t)
        R = rng.uniform(.18, .38) * H + p0[2] * .3
        p2 = np.array([p0[0], p0[1], 0]) + out * R + np.array([0, 0, -.05])
        p1 = p0 + out * R * .45 + Z * (.25 + .15 * p0[2])
        pts = [(1 - s) ** 2 * p0 + 2 * (1 - s) * s * p1 + s * s * p2 + np.array([0, 0, 0]) for s in np.linspace(0, 1, 10)]
        pts = [p + rng.normal(0, .015, 3) * (0 < i < 9) for i, p in enumerate(pts)]
        rr = min(r0 * .55, .06) * rng.uniform(.7, 1.1)
        roots.append((pts, [rr * (1 - .35 * s) for s in np.linspace(0, 1, 10)]))
    for b in [b for b in plan['branches'] if b.level == 1]:
        for k in range(int(rng.integers(0, 2))):
            p0, _, r0 = b.sample(rng.uniform(.3, .8))
            if p0[2] < 1.0:
                continue
            pts = [p0 + np.array([rng.normal(0, .03), rng.normal(0, .03), -p0[2] * s - .05 * s]) for s in np.linspace(0, 1, 6)]
            roots.append((pts, [.012] * 6))
    # trunk base: the trunk of Rhizophora starts at the root junction; shift it so roots carry it
    def extra(mb, lod):
        for i, (pts, radii) in enumerate(roots):
            nr = {0: 6, 1: 4, 2: 3}[lod]
            pts2, radii2 = resample(pts, radii, {0: 1, 1: 2, 2: 3}[lod])
            if lod == 2 and radii[0] < .02:
                continue
            tube(mb, pts2, radii2, nr, 0, tile=BARK_TILE['mangrove'], level=.25, hmax=H, rnd=(i * .37) % 1, cap=True)
    plan.setdefault('extras', []).append(extra)


# ---------------------------------------------------------------------------
# palms
# ---------------------------------------------------------------------------
PALMS = {
    'coconut': dict(height=(15, 25), r_top=.14, r_base=.24, curve=(10, 22), fronds=(24, 30), frond_len=(4.2, 5.6), width=1.4,
                    elev=(70, -45), droop=1.1, fold=38, fruit=(.13, 10, 18, (.42, .40, .12))),
    'date': dict(height=(15, 22), r_top=.26, r_base=.32, curve=(0, 5), fronds=(40, 52), frond_len=(3.2, 4.2), width=1.0,
                 elev=(80, -55), droop=.45, fold=-28, fruit=(.08, 4, 7, (.75, .38, .08))),
}


def gen_palm(kind, seed):
    rng = np.random.default_rng(seed)
    c = PALMS[kind]
    H = rng.uniform(*c['height'])
    crown_h = 1.2 if kind == 'coconut' else 1.6
    Ht = H - crown_h
    lean = math.radians(rng.uniform(*c['curve']))
    az = rng.uniform(0, 2 * math.pi)
    hor = np.array([math.cos(az), math.sin(az), 0])
    pts = []
    n = 30
    for i in range(n + 1):
        t = i / n
        # leaning base that curves back toward vertical (banana shape for coconut)
        off = hor * math.sin(lean) * Ht * (t - .45 * t * t)
        pts.append(off + Z * Ht * t + rng.normal(0, .01, 3) * (0 < i < n))
    radii = [c['r_base'] + (c['r_top'] - c['r_base']) * min(1, t * 3) ** .7 + .12 * math.exp(-t * Ht / .5) for t in np.linspace(0, 1, n + 1)]
    top = pts[-1]
    fronds = []
    nf = int(rng.integers(*c['fronds']))
    fa = rng.uniform(0, 2 * math.pi)
    for k in range(nf):
        fa += math.radians(137.5)
        age = k / max(nf - 1, 1)  # 0 young (upright) .. 1 old (drooping)
        elev = math.radians(c['elev'][0] + (c['elev'][1] - c['elev'][0]) * age + rng.uniform(-8, 8))
        L = rng.uniform(*c['frond_len']) * (.75 + .25 * min(1, age * 2.5))
        d = np.array([math.cos(fa) * math.cos(elev), math.sin(fa) * math.cos(elev), math.sin(elev)])
        base = top + Z * (crown_h * .25 * (1 - age)) + np.array([math.cos(fa), math.sin(fa), 0]) * c['r_top'] * .8
        fronds.append(dict(base=base, d=d, L=L, droop=c['droop'] * rng.uniform(.8, 1.2) * (.6 + .6 * age), rnd=rng.random(), key=rng.random(), age=age))
    fruits = []
    fr = c['fruit']
    for k in range(int(rng.integers(fr[1], fr[2]))):
        a = rng.uniform(0, 2 * math.pi)
        fruits.append(top + np.array([math.cos(a), math.sin(a), 0]) * (c['r_top'] + fr[0] * rng.uniform(.8, 1.6)) - Z * rng.uniform(.05, .5))
    return dict(kind=kind, H=H, pts=pts, radii=radii, fronds=fronds, fruits=fruits, seed=seed, cfg=c)


def mesh_palm(plan, lod):
    c = plan['cfg']; H = plan['H']
    mb = MB()
    sp = 'palm_' + plan['kind']
    stride, nr = {0: (1, 14), 1: (2, 9), 2: (5, 6)}[lod]
    pts, radii = resample(plan['pts'], plan['radii'], stride)
    tube(mb, pts, radii, nr, 0, tile=BARK_TILE[sp], level=0, hmax=H, cap=True,
         lobe=lambda t, a, z: 1 + .03 * math.sin(9 * a) if plan['kind'] == 'date' else 1)
    segs, cols = {0: (14, 5), 1: (8, 3), 2: (4, 3)}[lod]
    for fr in plan['fronds']:
        if lod == 2 and fr['key'] < .3:
            continue
        p = fr['base'].copy(); d = fr['d'].copy()
        P = [p.copy()]
        for i in range(segs):
            d = nz(d - Z * fr['droop'] * 1.6 / segs * (.4 + i / segs))
            p = p + d * fr['L'] / segs
            P.append(p.copy())
        P = np.array(P)
        T, _, _ = frames(P)
        hw = c['width'] / 2
        fold = math.radians(c['fold'] + 10 * fr['age'])
        rows = []
        for i in range(segs + 1):
            side = nz(np.cross(T[i], Z)) if abs(T[i][2]) < .98 else perp(T[i])
            upv = nz(np.cross(side, T[i]))
            if upv[2] < 0:
                upv = -upv
            row = []
            taper = math.sin(math.pi * min(1, .1 + .9 * i / segs)) ** .3 if i else .25
            for k in range(cols):
                s = -1 + 2 * k / (cols - 1)
                lat = s * hw * math.cos(fold) * (.35 + .65 * taper)
                drop = abs(s) ** 1.4 * hw * math.sin(fold) * (.35 + .65 * taper)
                q = P[i] + side * lat - upv * drop
                nn = nz(upv + side * s * math.sin(fold) * .8)
                row.append(mb.v(q, nn, (1., min(1, q[2] / H), fr['rnd'], 1.)))
            rows.append(row)
        for i in range(segs):
            for k in range(cols - 1):
                ua, ub = k / (cols - 1), (k + 1) / (cols - 1)
                va, vb = i / segs, (i + 1) / segs
                mb.f([rows[i][k], rows[i][k + 1], rows[i + 1][k + 1], rows[i + 1][k]], [(ua, va), (ub, va), (ub, vb), (ua, vb)], 1)
    if lod < 2:
        fr = c['fruit']
        for i, q in enumerate(plan['fruits']):
            sphere(mb, q, fr[0], 2, nseg=8 if lod == 0 else 5, nring=5 if lod == 0 else 3, rnd=(i * .31) % 1, hmax=H, squash=1.15 if plan['kind'] == 'date' else 1.05)
    return mb


# ---------------------------------------------------------------------------
# reeds / cattails
# ---------------------------------------------------------------------------
def blade_path(base, d0, L, droop, segs, rng, twist=0.):
    p = np.asarray(base, float); d = nz(np.asarray(d0, float))
    P, S = [p.copy()], []
    side = perp(d)
    for i in range(segs):
        d = nz(d - Z * droop / segs * (1 + 2 * i / segs) + rng.normal(0, .02, 3))
        p = p + d * L / segs
        P.append(p.copy())
    P = np.array(P)
    T, _, _ = frames(P)
    for i in range(len(P)):
        sd = nz(np.cross(T[i], Z)) if abs(T[i][2]) < .97 else nz(side - T[i] * np.dot(side, T[i]))
        sd = rodrigues(sd, T[i], twist * i / max(len(P) - 1, 1))
        S.append(sd)
    return P, S


def gen_reed(kind, seed):
    rng = np.random.default_rng(seed)
    return dict(kind=kind, seed=seed, H=rng.uniform(2.0, 3.0) if kind == 'phragmites' else rng.uniform(1.6, 2.3))


def mesh_reed(plan, lod):
    rng = np.random.default_rng(plan['seed'])
    mb = MB(); H = plan['H']
    if plan['kind'] == 'phragmites':
        nculm = int(rng.integers(13, 18))
        keep = {0: 1., 1: .7, 2: .45}[lod]
        for c in range(nculm):
            a = rng.uniform(0, 2 * math.pi); rr = .2 * math.sqrt(rng.random())
            base = np.array([math.cos(a) * rr, math.sin(a) * rr, 0])
            h = H * rng.uniform(.75, 1.0)
            lean = nz(Z + np.array([math.cos(a), math.sin(a), 0]) * rng.uniform(.05, .25))
            n = {0: 7, 1: 4, 2: 3}[lod]
            pts = [base + lean * h * t + np.array([1, 0, 0]) * .0 for t in np.linspace(0, 1, n)]
            pts = [p - np.array([0, 0, 0]) + nz(np.array([math.cos(a), math.sin(a), 0])) * .15 * h * t * t for p, t in zip(pts, np.linspace(0, 1, n))]
            if rng.random() > keep and c > 3:
                continue
            tube(mb, pts, list(np.linspace(.0065, .003, n)), {0: 4, 1: 3, 2: 3}[lod], 0, tile=(.05, .5), level=.3, hmax=H, rnd=rng.random(), cap=False)
            top, tdir = pts[-1], nz(pts[-1] - pts[-2])
            nleaf = {0: 8, 1: 5, 2: 3}[lod]
            col = int(rng.integers(4))
            for k in range(nleaf):
                t = .22 + .7 * k / nleaf
                p = pts[0] + (pts[-1] - pts[0]) * t
                ang = rng.uniform(0, 2 * math.pi)
                d = nz(tdir * .9 + np.array([math.cos(ang), math.sin(ang), 0]) * 1.1)
                P, S = blade_path(p, d, rng.uniform(.3, .45), .9, {0: 4, 1: 3, 2: 2}[lod], rng, twist=rng.uniform(-.8, .8))
                strip(mb, P, [.026] * len(P), S, 1, uv_cols=(col / 4 + .01, (col + 1) / 4 - .01), rnd=rng.random(), hmax=H)
            # plume: two crossed bent cards
            pl = rng.uniform(.25, .38)
            pcol = int(rng.integers(4))
            for rot in ((0, 1) if lod < 2 else (0,)):
                P, S = blade_path(top - tdir * .02, nz(tdir + rng.normal(0, .15, 3)), pl, .35, 3 if lod < 2 else 1, rng)
                S = [rodrigues(s, nz(P[-1] - P[0]), rot * math.pi / 2) for s in S]
                strip(mb, P, [.10] * len(P), S, 2, uv_cols=(pcol / 4, (pcol + 1) / 4), rnd=rng.random(), hmax=H)
    else:  # cattail (Typha)
        nleaf = {0: 22, 1: 14, 2: 8}[lod]
        for k in range(nleaf):
            a = rng.uniform(0, 2 * math.pi); rr = .08 * math.sqrt(rng.random())
            base = np.array([math.cos(a) * rr, math.sin(a) * rr, 0])
            d = nz(Z * 4 + np.array([math.cos(a), math.sin(a), 0]) * rng.uniform(.2, .9))
            P, S = blade_path(base, d, H * rng.uniform(.7, 1.0), rng.uniform(.15, .6), {0: 6, 1: 4, 2: 3}[lod], rng, twist=rng.uniform(-1.5, 1.5))
            col = int(rng.integers(4))
            strip(mb, P, list(np.linspace(.024, .016, len(P))), S, 1, uv_cols=(col / 4 + .02, (col + 1) / 4 - .02), rnd=rng.random(), hmax=H)
        nsp = {0: 5, 1: 4, 2: 3}[lod]
        for k in range(nsp):
            a = rng.uniform(0, 2 * math.pi); rr = .06 * math.sqrt(rng.random())
            base = np.array([math.cos(a) * rr, math.sin(a) * rr, 0])
            h = H * rng.uniform(.8, 1.0)
            lean = nz(Z + np.array([math.cos(a), math.sin(a), 0]) * rng.uniform(.02, .1))
            n = {0: 5, 1: 3, 2: 2}[lod]
            stalk = [base + lean * h * t for t in np.linspace(0, 1, n)]
            tube(mb, stalk, [.005] * n, 3, 0, tile=(.05, .5), level=.3, hmax=H, rnd=rng.random(), cap=True)
            sl = rng.uniform(.15, .22)
            s0 = base + lean * (h - .14 - sl)
            spike = [s0 + lean * sl * t for t in np.linspace(0, 1, 3 if lod < 2 else 2)]
            tube(mb, spike, [.012, .015, .012][:len(spike)] if lod < 2 else [.013, .013], {0: 9, 1: 6, 2: 5}[lod], 3, tile=(.1, .2), level=.5, hmax=H, rnd=rng.random(), cap=True)
    return mb


# ---------------------------------------------------------------------------
# grapevine row module
# ---------------------------------------------------------------------------
GRAPE_VARIANTS = {'a': dict(grapes=(.10, .04, .16), full=1.0), 'b': dict(grapes=(.55, .62, .25), full=1.0), 'c': dict(grapes=None, full=.6)}


def gen_vine(variant, seed):
    rng = np.random.default_rng(seed)
    return dict(variant=variant, seed=seed, H=rng.uniform(1.5, 1.65), module=6.0, n_vines=5)


def mesh_vine(plan, lod):
    rng = np.random.default_rng(plan['seed'])
    v = GRAPE_VARIANTS[plan['variant']]
    mb = MB(); H = plan['H']
    M = plan['module']
    # post (weathered wood, square-ish via 4-sided tube) at x=0
    tube(mb, [np.array([0, 0, -0.0]), np.array([0, 0, H + .25])], [.055, .05], 4, 4, tile=(.5, 2.0), level=0, hmax=H, cap=True, ucount=1)
    # wires
    for wz in (.9, 1.2, H - .05):
        tube(mb, [np.array([0, 0, wz]), np.array([M, 0, wz])], [.0018, .0018], 3, 3, tile=(1, 1), level=0, hmax=H, cap=False)
    crown = (np.array([M / 2, 0, 1.2]), np.array([M / 2, .35, .45]))
    for k in range(plan['n_vines']):
        x0 = .6 + 1.2 * k
        cord = .9
        trunk = [np.array([x0, 0, 0]) + np.array([rng.normal(0, .02), rng.normal(0, .015), z]) for z in np.linspace(0, cord - .04, 6)]
        nr = {0: 7, 1: 5, 2: 4}[lod]
        tube(mb, trunk, list(np.linspace(.04, .03, 6)), nr, 0, tile=BARK_TILE['grape'], level=0, hmax=H, rnd=rng.random(), cap=False,
             lobe=lambda t, a, z: 1 + .12 * math.sin(3 * a + 8 * t))
        for side in (-1, 1):
            arm = [trunk[-1] + np.array([side * .55 * t, rng.normal(0, .01), .04 * math.sin(math.pi * t) + .01 * t]) for t in np.linspace(0, 1, 5)]
            tube(mb, arm, list(np.linspace(.028, .012, 5)), {0: 6, 1: 4, 2: 3}[lod], 0, tile=BARK_TILE['grape'], level=.3, hmax=H, rnd=rng.random(), cap=True)
            nshoot = int(5 * v['full']) + 1
            for s in range(nshoot):
                sx = x0 + side * (.06 + .5 * (s + rng.uniform(.1, .9)) / nshoot)
                base = np.array([sx, 0, cord + .03])
                top = np.array([sx + rng.normal(0, .06), rng.normal(0, .06), H + rng.uniform(-.1, .05)])
                spts = [base + (top - base) * t + np.array([0, .04 * math.sin(math.pi * t) * side, 0]) for t in np.linspace(0, 1, 4)]
                if lod < 2:
                    tube(mb, spts, [.007, .006, .005, .004], 3, 0, tile=BARK_TILE['grape'], level=.6, hmax=H, rnd=rng.random(), cap=False, ucount=1)
                ncard = {0: 4, 1: 2, 2: 1}[lod]
                for c in range(ncard):
                    t = (c + rng.uniform(.1, .9)) / ncard
                    p = base + (top - base) * (.1 + .8 * t)
                    ys = 1 if rng.random() < .5 else -1
                    up = nz(np.array([rng.normal(0, .4), ys * rng.uniform(.4, .9), rng.uniform(.2, .9)]))
                    nrm = nz(np.array([rng.normal(0, .3), ys, rng.uniform(-.2, .3)]))
                    nrm = nz(nrm - up * np.dot(nrm, up))
                    size = .6 * rng.uniform(.8, 1.1) * {0: 1, 1: 1.35, 2: 1.9}[lod]
                    card(mb, p - up * size * .15, up, nrm, size, 1, crown, rng.random(), droop=.15)
        if v['grapes'] and lod < 2:
            for g in range(int(rng.integers(4, 7))):
                cx = x0 + rng.uniform(-.45, .45)
                top = np.array([cx, rng.normal(0, .08), cord - .02])
                L = rng.uniform(.12, .18)
                if lod == 0:
                    for b in range(14):
                        t = b / 13
                        rr = (1 - t * .7) * .035
                        a = b * 2.4
                        sphere(mb, top + np.array([math.cos(a) * rr, math.sin(a) * rr, -L * t]), .0085, 2, nseg=5, nring=3, hmax=H)
                else:
                    tube(mb, [top, top - Z * L], [.035, .008], 5, 2, tile=(1, 1), hmax=H, cap=True)
    return mb


# ---------------------------------------------------------------------------
# field crops
# ---------------------------------------------------------------------------
def gen_corn(seed):
    rng = np.random.default_rng(seed)
    return dict(seed=seed, H=rng.uniform(2.0, 2.5))


def mesh_corn(plan, lod):
    rng = np.random.default_rng(plan['seed']); mb = MB(); Hmax = plan['H']
    row_az = 0.0
    for k in range(3):
        base = np.array([(k - 1) * rng.uniform(.18, .22), rng.normal(0, .02), 0])
        h = plan['H'] * rng.uniform(.9, 1.0)
        lean = nz(Z + rng.normal(0, .03, 3) * np.array([1, 1, 0]))
        n = {0: 8, 1: 5, 2: 3}[lod]
        stalk = [base + lean * h * t + np.array([.03 * math.sin(3 * t + k), 0, 0]) * t for t in np.linspace(0, 1, n)]
        tube(mb, stalk, list(np.linspace(.014, .006, n)), {0: 5, 1: 4, 2: 3}[lod], 0, tile=(.3, 2.0), level=.2, hmax=Hmax, rnd=rng.random(), cap=True, ucount=1)
        nleaf = {0: 13, 1: 9, 2: 6}[lod]
        az0 = row_az + math.pi / 2 + rng.normal(0, .3)  # leaves orient across the row
        for i in range(nleaf):
            t = .1 + .78 * i / nleaf
            p = base + lean * h * t
            az = az0 + (math.pi if i % 2 else 0) + rng.normal(0, .25)
            el = math.radians(rng.uniform(35, 55) + 15 * t)
            d = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
            L = (.55 + .4 * math.sin(math.pi * min(1, t * 1.15))) * rng.uniform(.9, 1.1)
            P, S = blade_path(p, d, L, rng.uniform(.9, 1.4), {0: 6, 1: 4, 2: 3}[lod], rng, twist=rng.uniform(-.6, .6))
            col = int(rng.integers(4))
            strip(mb, P, list(np.linspace(.09, .05, len(P))), S, 1, uv_cols=(col / 4 + .01, (col + 1) / 4 - .01),
                  fold=.12 if lod == 0 else 0., rnd=rng.random(), hmax=Hmax)
        # ear (husk-wrapped) at ~45 % height
        if lod < 2:
            p = base + lean * h * .45
            ed = nz(lean + np.array([math.cos(az0), math.sin(az0), 0]) * .5)
            col = int(rng.integers(4))
            ear = [p + ed * .22 * t for t in np.linspace(0, 1, 4)]
            tube(mb, ear, [.02, .027, .022, .01], 6 if lod == 0 else 4, 0, tile=(.3, 2.0), level=.5, hmax=Hmax, cap=True,
                 ucount=None)
            # remap ear UVs into the solid centre of a leaf column happens via tile (1,1); acceptable
        # tassel
        top = stalk[-1]
        ntas = {0: 8, 1: 5, 2: 2}[lod]
        for i in range(ntas):
            a = i * 2.4 + rng.uniform(-.2, .2)
            d = nz(Z * (2.5 if i == 0 else rng.uniform(.3, 1.0)) + np.array([math.cos(a), math.sin(a), 0]))
            P, S = blade_path(top - Z * .06, d, rng.uniform(.18, .3), .5, 2, rng)
            col = int(rng.integers(4))
            strip(mb, P, [.03] * len(P), S, 2, uv_cols=(col / 4, (col + 1) / 4), rnd=rng.random(), hmax=Hmax, vrange=(.25, 1))
    return mb


def gen_wheat(variant, seed):
    rng = np.random.default_rng(seed)
    return dict(seed=seed, variant=variant, H=rng.uniform(.8, 1.0))


def mesh_wheat(plan, lod):
    rng = np.random.default_rng(plan['seed']); mb = MB(); Hm = plan['H']
    ripe = plan['variant'] != 'green'
    nst = {0: 40, 1: 26, 2: 14}[lod]
    for k in range(nst):
        a = rng.uniform(0, 2 * math.pi); r = .13 * math.sqrt(rng.random())
        base = np.array([math.cos(a) * r, math.sin(a) * r, 0])
        h = plan['H'] * rng.uniform(.85, 1.0) - .09
        lean = nz(Z + np.array([math.cos(a), math.sin(a), 0]) * rng.uniform(.0, .12) + rng.normal(0, .04, 3))
        n = 4 if lod == 0 else 3
        nod = .12 if ripe else .03
        pts = [base + lean * h * t + nz(np.array([math.cos(a), math.sin(a), 0])) * nod * h * t ** 3 for t in np.linspace(0, 1, n)]
        tube(mb, pts, [.0025, .002, .0018, .0015][:n], 3, 0, tile=(.05, .5), level=.3, hmax=Hm, rnd=rng.random(), cap=False, ucount=1)
        tdir = nz(pts[-1] - pts[-2])
        if ripe:
            tdir = nz(tdir + nz(np.array([math.cos(a), math.sin(a), 0])) * .25 - Z * .1)
        col = int(rng.integers(0, 2)) if ripe else int(rng.integers(2, 4))
        ear_len = .2
        for rot in ((0, 1) if lod < 2 else (0,)):
            side = rodrigues(perp(tdir), tdir, rng.uniform(0, math.pi) + rot * math.pi / 2)
            P = [pts[-1] - tdir * .045 + tdir * ear_len * t for t in (0, 1)]
            strip(mb, P, [.05, .05], [side, side], 1, uv_cols=(col / 4, (col + 1) / 4), rnd=rng.random(), hmax=Hm)
        if not ripe and lod < 2:
            for j in range(2):
                p = base + lean * h * rng.uniform(.15, .55)
                az = a + rng.uniform(-1.5, 1.5) + math.pi * j
                d = nz(np.array([math.cos(az), math.sin(az), 1.6]))
                P, S = blade_path(p, d, rng.uniform(.2, .3), .7, 3, rng)
                cc = int(rng.integers(4))
                strip(mb, P, [.013] * len(P), S, 2, uv_cols=(cc / 4 + .02, (cc + 1) / 4 - .02), rnd=rng.random(), hmax=Hm)
    return mb


def gen_rice(variant, seed):
    rng = np.random.default_rng(seed)
    H = {'vegetative': (.6, .7), 'heading': (.8, .9), 'ripening': (.9, 1.0)}[variant]
    return dict(seed=seed, variant=variant, H=rng.uniform(*H))


def mesh_rice(plan, lod):
    rng = np.random.default_rng(plan['seed']); mb = MB(); Hm = plan['H']
    var = plan['variant']
    ntil = {0: 20, 1: 13, 2: 8}[lod]
    for k in range(ntil):
        a = rng.uniform(0, 2 * math.pi); r = .045 * math.sqrt(rng.random())
        base = np.array([math.cos(a) * r, math.sin(a) * r, 0])
        out = np.array([math.cos(a), math.sin(a), 0])
        h = plan['H'] * rng.uniform(.75, .95) * (.85 if var != 'vegetative' else 1)
        lean = nz(Z + out * rng.uniform(.1, .3))
        n = 3
        pts = [base + lean * h * t for t in np.linspace(0, 1, n)]
        tube(mb, pts, [.003, .0025, .002], 3, 0, tile=(.05, .5), level=.3, hmax=Hm, rnd=rng.random(), cap=False, ucount=1)
        nleaf = {0: 3, 1: 2, 2: 1}[lod]
        for j in range(nleaf):
            p = base + lean * h * rng.uniform(.05, .35)
            az = a + rng.uniform(-.8, .8)
            d = nz(np.array([math.cos(az), math.sin(az), 0]) * rng.uniform(.25, .6) + Z)
            P, S = blade_path(p, d, plan['H'] * rng.uniform(.55, .85), rng.uniform(.4, .9), {0: 5, 1: 3, 2: 2}[lod], rng, twist=rng.uniform(-.7, .7))
            cc = int(rng.integers(4))
            strip(mb, P, [.014] * len(P), S, 1, uv_cols=(cc / 4 + .02, (cc + 1) / 4 - .02), rnd=rng.random(), hmax=Hm)
        if var != 'vegetative':
            droop = .9 if var == 'heading' else 1.6
            d = nz(nz(pts[-1] - pts[-2]) + out * .3)
            for rot in ((0, 1) if lod < 2 else (0,)):
                P, S = blade_path(pts[-1] - Z * .01, d, rng.uniform(.2, .26), droop, 3 if lod < 2 else 2, rng)
                S = [rodrigues(s, d, rot * math.pi / 2) for s in S]
                cc = int(rng.integers(4))
                strip(mb, P, [.05] * len(P), S, 2, uv_cols=(cc / 4, (cc + 1) / 4), rnd=rng.random(), hmax=Hm, vrange=(.15, 1))
    return mb


# ---------------------------------------------------------------------------
# hay bales
# ---------------------------------------------------------------------------
def mesh_round_bale(plan, lod):
    mb = MB()
    R, W, sag = plan['R'], plan['W'], plan['sag']
    nseg = {0: 40, 1: 20, 2: 12}[lod]
    nring = {0: 8, 1: 4, 2: 2}[lod]
    rng = np.random.default_rng(plan['seed'])
    ph = rng.uniform(0, 6.28, 4)

    def surf(th, y):  # cylinder axis along Y, rounded shoulders
        e = abs(2 * y / W)
        shoulder = .06 * max(0, (e - .8) / .2) ** 2
        r = R * (1 - shoulder) * (1 + .012 * math.sin(5 * th + ph[0]) + .008 * math.sin(11 * th + ph[1]) * math.cos(9 * y))
        x, z = r * math.cos(th), r * math.sin(th)
        if z < -R + sag:  # flattened ground contact
            z = -R + sag + (z + R - sag) * .25
        return np.array([x, y, z + R - sag * .25])

    rows = []
    circ = 2 * math.pi * R
    for i in range(nring + 1):
        y = -W / 2 + W * i / nring
        row = []
        for j in range(nseg + 1):
            th = 2 * math.pi * j / nseg
            p = surf(th, y)
            row.append(mb.v(p, np.array([math.cos(th), 0, math.sin(th)]), (1., p[2] / (2 * R), .5, 0.)))
        rows.append(row)
    for i in range(nring):
        for j in range(nseg):
            u0, u1 = j / nseg * circ / 2.0, (j + 1) / nseg * circ / 2.0
            v0, v1 = i / nring * W / 2.0, (i + 1) / nring * W / 2.0
            # fibres (texture V) wrap around the circumference
            mb.f([rows[i][j], rows[i][j + 1], rows[i + 1][j + 1], rows[i + 1][j]], [(v0, u0), (v0, u1), (v1, u1), (v1, u0)], 0)
    # end faces (v2): concentric rings with a slight convex bulge + irregular relief; photo straw texture
    # (T_hay_End) mapped radially (disc fills the UV square). No drawn spiral.
    ne = {0: 7, 1: 3, 2: 1}[lod]
    bulge = plan.get('bulge', .035)
    zc = R - sag * .25
    for sgn in (-1, 1):
        y = W / 2 * sgn
        C = np.array([0, y, zc])
        ax = np.array([0, sgn, 0.])
        rings_e = []
        for k in range(ne + 1):
            q = k / ne
            row = []
            for j in range(nseg + 1 if k else 1):
                th = 2 * math.pi * j / nseg
                rim = surf(th, y)
                relief = .006 * math.sin(7 * th + ph[2] + 9 * q) * math.sin(math.pi * q) if lod == 0 else 0
                p = C + (rim - C) * q + ax * (bulge * (1 - q * q) + relief)
                radial = nz(np.array([rim[0], 0, rim[2] - zc])) if k else np.zeros(3)
                nrm = nz(ax + radial * (2 * bulge * q / R) * 4)
                row.append((mb.v(p, nrm, (1., p[2] / (2 * R), .5, 0.)), (.5 + .5 * q * math.cos(th), .5 + .5 * q * math.sin(th))))
            rings_e.append(row)
        for k in range(ne):
            a, b = rings_e[k], rings_e[k + 1]
            for j in range(nseg):
                if len(a) == 1:
                    mb.f([a[0][0], b[j][0], b[j + 1][0]], [a[0][1], b[j][1], b[j + 1][1]], 1)
                else:
                    mb.f([a[j][0], b[j][0], b[j + 1][0], a[j + 1][0]], [a[j][1], b[j][1], b[j + 1][1], a[j + 1][1]], 1)
    # loose straw strands sticking out of the ends and the wrap (thin ribbons, side straw material)
    nstr = {0: 56, 1: 18, 2: 0}[lod]
    srng = np.random.default_rng(plan['seed'] + 5)
    for k in range(nstr):
        th = srng.uniform(0, 2 * math.pi)
        if srng.random() < .6:  # from an end face, mostly near the rim
            sgn = 1 if srng.random() < .5 else -1
            q = math.sqrt(srng.uniform(.15, 1.0))
            rim = surf(th, W / 2 * sgn)
            C = np.array([0, W / 2 * sgn, zc])
            p0 = C + (rim - C) * q + np.array([0, sgn, 0]) * bulge * (1 - q * q)
            radial = nz(np.array([rim[0], 0, rim[2] - zc]))
            d = nz(np.array([0, sgn, 0]) * srng.uniform(.3, 1) + radial * srng.uniform(.2, .8) + srng.normal(0, .4, 3))
        else:  # from the wrap
            y = srng.uniform(-W / 2, W / 2)
            p0 = surf(th, y)
            tang = np.array([-math.sin(th), 0, math.cos(th)]) * (1 if srng.random() < .5 else -1)
            radial = np.array([math.cos(th), 0, math.sin(th)])
            d = nz(tang * .9 + radial * srng.uniform(.1, .5) + srng.normal(0, .3, 3))
        if p0[2] < .05:
            continue
        if p0[2] > 1.6 * R:  # keep strands from raising the bale's height: point them sideways/down on top
            d = nz(d * np.array([1, 1, 0]) - Z * .3)
        L = srng.uniform(.07, .22)
        P = [p0 - d * .01, p0 + d * L * .5 - Z * L * .08, p0 + d * L - Z * L * .25]
        sd = nz(np.cross(d, Z)) if abs(d[2]) < .95 else np.array([1., 0, 0])
        u0 = srng.uniform(0, .95)
        strip(mb, P, [.008, .006, .003], [sd] * 3, 0, uv_cols=(u0, u0 + .004), rnd=srng.random(), hmax=2 * R, level=1., vrange=(0, L / 2.0))
    return mb


def mesh_square_bale(plan, lod):
    mb = MB()
    L, Wd, Hh = plan['dims']
    nx, ny, nz_ = {0: (6, 3, 3), 1: (3, 2, 2), 2: (1, 1, 1)}[lod]
    rng = np.random.default_rng(plan['seed'])
    ph = rng.uniform(0, 6.28, 3)
    tile = 2.0

    def jitter(p):
        b = .012 * math.sin(7 * p[0] + ph[0]) * math.sin(9 * p[2] + ph[1]) + .008 * math.sin(13 * p[1] + ph[2])
        return p + np.array([0, b, b * .5]) * (lod == 0)

    # faces: (origin, U axis, V axis, normal, nu, nv, material)
    faces = [
        (np.array([-L / 2, -Wd / 2, 0]), np.array([L, 0, 0]), np.array([0, 0, Hh]), np.array([0, -1, 0]), nx, nz_),
        (np.array([L / 2, Wd / 2, 0]), np.array([-L, 0, 0]), np.array([0, 0, Hh]), np.array([0, 1, 0]), nx, nz_),
        (np.array([-L / 2, Wd / 2, Hh]), np.array([L, 0, 0]), np.array([0, -Wd, 0]), np.array([0, 0, 1]), nx, ny),
        (np.array([-L / 2, -Wd / 2, 0]), np.array([0, Wd, 0]), np.array([L, 0, 0]), np.array([0, 0, -1]), ny, nx),
        (np.array([-L / 2, Wd / 2, 0]), np.array([0, -Wd, 0]), np.array([0, 0, Hh]), np.array([-1, 0, 0]), ny, nz_),
        (np.array([L / 2, -Wd / 2, 0]), np.array([0, Wd, 0]), np.array([0, 0, Hh]), np.array([1, 0, 0]), ny, nz_),
    ]
    for o, U, V, n, nu, nv in faces:
        grid = [[mb.v(jitter(o + U * i / nu + V * j / nv), n, (1., (o + V * j / nv)[2] / Hh, .5, 0.)) for i in range(nu + 1)] for j in range(nv + 1)]
        lu, lv = np.linalg.norm(U), np.linalg.norm(V)
        for j in range(nv):
            for i in range(nu):
                # straw fibres run along the bale length (texture V along X when U is X)
                uvf = (lambda a, b: (b * lv / tile, a * lu / tile)) if abs(U[0]) > 0 else (lambda a, b: (a * lu / tile, b * lv / tile))
                mb.f([grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]],
                     [uvf(i / nu, j / nv), uvf((i + 1) / nu, j / nv), uvf((i + 1) / nu, (j + 1) / nv), uvf(i / nu, (j + 1) / nv)], 0)
    # twine bands (2 for small, 3 for large) as slightly raised dark strips on top/sides
    return mb


# ---------------------------------------------------------------------------
# asset registry
# ---------------------------------------------------------------------------
SPECIES = {
    'birch': dict(biomes=['temperate', 'boreal'], land_use=['forest', 'woodland_edge', 'urban_park'], latin='Betula pendula/pubescens (generic)'),
    'oak': dict(biomes=['temperate', 'mediterranean'], land_use=['forest', 'pasture_parkland', 'urban_park'], latin='Quercus robur/petraea (generic)'),
    'apple': dict(biomes=['temperate', 'mediterranean'], land_use=['orchard'], latin='Malus domestica', placement={'row_spacing_m': 4.0, 'in_row_spacing_m': 2.0}),
    'acacia': dict(biomes=['tropical_savanna', 'arid_desert'], land_use=['savanna', 'pasture', 'scrub'], latin='Vachellia (Acacia) tortilis'),
    'olive': dict(biomes=['mediterranean'], land_use=['orchard', 'olive_grove'], latin='Olea europaea', placement={'row_spacing_m': 6.0, 'in_row_spacing_m': 6.0}),
    'palm': dict(biomes=['tropical_rainforest', 'tropical_savanna', 'arid_desert', 'mediterranean'], land_use=['plantation', 'coastal', 'oasis', 'urban_park'], latin='Cocos nucifera / Phoenix dactylifera'),
    'mangrove': dict(biomes=['wetland', 'tropical_rainforest', 'tropical_savanna'], land_use=['mangrove', 'coastal_wetland'], latin='Rhizophora-like'),
    'reeds': dict(biomes=['wetland', 'temperate', 'boreal', 'mediterranean', 'tropical_savanna'], land_use=['wetland', 'riparian', 'marsh'], latin='Phragmites australis / Typha latifolia'),
    'grapevine': dict(biomes=['mediterranean', 'temperate'], land_use=['vineyard'], latin='Vitis vinifera (VSP trellis)',
                      placement={'row_spacing_m': 2.5, 'row_spacing_range_m': [2.0, 3.0], 'module_length_m': 6.0, 'tile_axis': '+X', 'vines_per_module': 5, 'vine_spacing_m': 1.2,
                                 'note': 'module carries one post at x=0; tile along +X every 6 m, add one extra post at the row end'}),
    'corn': dict(biomes=['temperate', 'tropical_savanna', 'mediterranean', 'tropical_rainforest'], land_use=['crop_green/corn', 'cropland'], latin='Zea mays',
                 placement={'row_spacing_m': 0.76, 'in_row_spacing_m': 0.2, 'cluster': '3 plants along local +X (one row segment of ~0.6 m)'}),
    'wheat': dict(biomes=['temperate', 'mediterranean', 'boreal', 'arid_desert'], land_use=['crop_cereal/wheat', 'cropland'], latin='Triticum aestivum',
                  placement={'clump_diameter_m': 0.28, 'note': 'dense scatter ~12-15 clumps per m2 for a closed canopy; arid_desert = irrigated only'}),
    'rice': dict(biomes=['tropical_rainforest', 'tropical_savanna', 'temperate'], land_use=['paddy'], latin='Oryza sativa',
                 placement={'hill_spacing_m': [0.2, 0.25], 'note': 'one transplanted hill per instance; place on flooded paddy grid'}),
    'hay_bale': dict(biomes=['temperate', 'boreal', 'mediterranean', 'tropical_savanna'], land_use=['pasture', 'hayfield', 'crop_harvested'], latin=None),
}

ASSETS = []  # (species, variant, subtype, builder)
for i, v in enumerate('abcd'):
    ASSETS.append(('birch', v, None, i))
for i, v in enumerate('abcd'):
    ASSETS.append(('oak', v, None, i))
for i, v in enumerate('abcd'):
    ASSETS.append(('apple', v, None, i))
for i, v in enumerate('abcd'):
    ASSETS.append(('acacia', v, None, i))
for i, v in enumerate('abcd'):
    ASSETS.append(('olive', v, None, i))
for i, v in enumerate(['coconut_a', 'coconut_b', 'coconut_c', 'date_a', 'date_b']):
    ASSETS.append(('palm', v, v.split('_')[0], i))
for i, v in enumerate('abcd'):
    ASSETS.append(('mangrove', v, None, i))
for i, v in enumerate(['phragmites_a', 'phragmites_b', 'cattail_a']):
    ASSETS.append(('reeds', v, v.split('_')[0], i))
for i, v in enumerate('abc'):
    ASSETS.append(('grapevine', v, None, i))
for i, v in enumerate('abc'):
    ASSETS.append(('corn', v, None, i))
for i, v in enumerate(['ripe_a', 'ripe_b', 'green_a']):
    ASSETS.append(('wheat', v, v.split('_')[0], i))
for i, v in enumerate(['vegetative', 'heading', 'ripening']):
    ASSETS.append(('rice', v, v, i))
for i, v in enumerate(['round_a', 'round_b', 'square_small', 'square_large']):
    ASSETS.append(('hay_bale', v, v.rsplit('_', 1)[0] if v.startswith('round') else v, i))

SPECIES_INDEX = {s: k for k, s in enumerate(SPECIES)}


def seed_for(sp, i):
    return 20261018 + 1000 * SPECIES_INDEX[sp] + 17 * i


def build_asset(sp, variant, sub, i):
    """Returns (lod meshes dict, materials list, meta)."""
    seed = seed_for(sp, i)
    meta = {'seed': seed}
    if sp in TREES:
        cfg = TREES[sp]
        plan = gen_tree(cfg, seed)
        if sp == 'mangrove':
            mangrove_roots(plan, cfg)
        mats = [bark_mat(sp), leaf_mat(sp)]
        if sp == 'apple':
            col = [(.55, .06, .04), (.62, .12, .05), (.45, .55, .12), (.70, .30, .06)][i]
            mats.append(material(f'apple_Fruit_{variant}', color=col, roughness=.35))
        lods = {}
        for lod in (0, 1, 2):
            mb, ncards = mesh_tree(plan, cfg, sp, lod)
            lods[lod] = mb
            meta[f'cards_lod{lod}'] = ncards
        meta['texture_sets'] = [f'T_{sp}_Bark', f'T_{sp}_LeafCard']
        meta['generator_params'] = {k: v for k, v in cfg.items() if k not in ('lobe',)}
        meta['branches'] = len(plan['branches'])
        return lods, mats, meta
    if sp == 'palm':
        plan = gen_palm(sub, seed)
        key = 'palm_' + sub
        mats = [bark_mat(key), atlas_mat(f'{key}_Frond', f'{key}_Frond', .5),
                material(f'{key}_Fruit', color=plan['cfg']['fruit'][3], roughness=.45)]
        meta['texture_sets'] = [f'T_{key}_Bark', f'T_{key}_Frond']
        meta['generator_params'] = {k: v for k, v in plan['cfg'].items()}
        meta['fronds'] = len(plan['fronds'])
        return {lod: mesh_palm(plan, lod) for lod in (0, 1, 2)}, mats, meta
    if sp == 'reeds':
        plan = gen_reed(sub, seed)
        mats = [material('reed_Stem', color=(.45, .42, .26), roughness=.6), atlas_mat('reed_Leaf', 'reed_Leaf'),
                atlas_mat('reed_Plume', 'reed_Plume'), material('cattail_Spike', 'T_cattail_Spike_BaseColor.png', 'T_cattail_Spike_Normal_GL.png', roughness=.9)]
        meta['texture_sets'] = ['T_reed_Leaf', 'T_reed_Plume', 'T_cattail_Spike']
        return {lod: mesh_reed(plan, lod) for lod in (0, 1, 2)}, mats, meta
    if sp == 'grapevine':
        plan = gen_vine(variant, seed)
        g = GRAPE_VARIANTS[variant]['grapes'] or (.3, .1, .3)
        mats = [bark_mat('grape'), leaf_mat('grape'), material(f'grape_Berry_{variant}', color=g, roughness=.3),
                material('vine_Wire', color=(.55, .56, .58), roughness=.35), material('vine_Post', 'T_acacia_Bark_BaseColor.jpg', 'T_acacia_Bark_Normal_GL.jpg', 'T_acacia_Bark_Roughness.jpg')]
        meta['texture_sets'] = ['T_grape_Bark', 'T_grape_LeafCard', 'T_acacia_Bark']
        lods = {lod: mesh_vine(plan, lod) for lod in (0, 1, 2)}
        meta['tris_per_vine_lod0_approx'] = int((lods[0].tris - 60) / plan['n_vines'])
        return lods, mats, meta
    if sp == 'corn':
        plan = gen_corn(seed)
        mats = [material('corn_Stalk', color=(.38, .50, .20), roughness=.6), atlas_mat('corn_Leaf', 'corn_Leaf'), atlas_mat('corn_Tassel', 'rice_Panicle')]
        meta['texture_sets'] = ['T_corn_Leaf', 'T_rice_Panicle']
        return {lod: mesh_corn(plan, lod) for lod in (0, 1, 2)}, mats, meta
    if sp == 'wheat':
        plan = gen_wheat(sub, seed)
        stem_col = (.80, .68, .40) if sub == 'ripe' else (.45, .55, .25)
        mats = [material(f'wheat_Stem_{sub}', color=stem_col, roughness=.6), atlas_mat('wheat_Ear', 'wheat_Ear'), atlas_mat('rice_Leaf', 'rice_Leaf')]
        meta['texture_sets'] = ['T_wheat_Ear', 'T_rice_Leaf']
        return {lod: mesh_wheat(plan, lod) for lod in (0, 1, 2)}, mats, meta
    if sp == 'rice':
        plan = gen_rice(variant, seed)
        leaf = 'reed_Leaf' if variant == 'ripening' else 'rice_Leaf'
        mats = [material('rice_Stem', color=(.48, .58, .25), roughness=.6), atlas_mat(leaf, leaf), atlas_mat('rice_Panicle', 'rice_Panicle')]
        meta['texture_sets'] = [f'T_{leaf}', 'T_rice_Panicle']
        return {lod: mesh_rice(plan, lod) for lod in (0, 1, 2)}, mats, meta
    if sp == 'hay_bale':
        rng = np.random.default_rng(seed)
        side = material('hay_Side', 'T_hay_Side_BaseColor.jpg', 'T_hay_Side_Normal_GL.png', 'T_hay_Side_Roughness.jpg', roughness=.9)
        end = material('hay_End', 'T_hay_End_BaseColor.jpg', 'T_hay_End_Normal_GL.png', 'T_hay_End_Roughness.jpg', roughness=.9)
        meta['texture_sets'] = ['T_hay_Side', 'T_hay_End']
        if variant.startswith('round'):
            plan = dict(seed=seed, R=.75 * rng.uniform(.98, 1.03), W=1.2 if variant == 'round_a' else 1.5, sag=.06 if variant == 'round_a' else .12)
            return {lod: mesh_round_bale(plan, lod) for lod in (0, 1, 2)}, [side, end], meta
        dims = (.92, .46, .36) if variant == 'square_small' else (2.4, 1.2, .9)
        plan = dict(seed=seed, dims=dims)
        return {lod: mesh_square_bale(plan, lod) for lod in (0, 1, 2)}, [side], meta
    raise KeyError(sp)


# ---------------------------------------------------------------------------
# rendering helpers
# ---------------------------------------------------------------------------
def setup_render(samples, transparent, view='AgX'):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'  # CPU only: UE GPU jobs may be running on this machine; never enable GPU compute here
    try:
        bpy.context.preferences.addons['cycles'].preferences.compute_device_type = 'NONE'
    except Exception:
        pass
    assert sc.cycles.device == 'CPU'
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    except Exception:
        pass
    sc.cycles.transparent_max_bounces = 64
    sc.cycles.max_bounces = 6
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 1
    sc.cycles.transmission_bounces = 2
    sc.render.film_transparent = transparent
    sc.view_settings.view_transform = view
    if view == 'AgX':
        for look in ('AgX - Medium High Contrast', 'Medium High Contrast'):
            try:
                sc.view_settings.look = look; break
            except Exception:
                pass
    else:
        sc.view_settings.look = 'None'
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGBA' if transparent else 'RGB'


def world(strength=1.0, color=(.75, .82, .95)):
    w = bpy.data.worlds.get('VegWorld') or bpy.data.worlds.new('VegWorld')
    bg = w.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (*color, 1); bg.inputs['Strength'].default_value = strength
    bpy.context.scene.world = w


def sun(energy=3.5, rot=(math.radians(50), 0, math.radians(35))):
    ob = bpy.data.objects.get('VegSun')
    if not ob:
        ld = bpy.data.lights.new('VegSun', 'SUN'); ld.angle = math.radians(1.5)
        ob = bpy.data.objects.new('VegSun', ld); bpy.context.scene.collection.objects.link(ob)
    ob.data.energy = energy; ob.rotation_euler = rot
    return ob


def camera():
    ob = bpy.data.objects.get('VegCam')
    if not ob:
        ob = bpy.data.objects.new('VegCam', bpy.data.cameras.new('VegCam')); bpy.context.scene.collection.objects.link(ob)
    bpy.context.scene.camera = ob
    return ob


def look_at(cam, eye, target):
    cam.location = Vector(eye)
    cam.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat('-Z', 'Y').to_euler()


def only_visible(objs):
    keep = set(o.name for o in objs)
    for o in bpy.data.objects:
        if o.type in ('MESH',):
            o.hide_render = o.name not in keep


def verts_world(ob):
    co = np.empty(len(ob.data.vertices) * 3, np.float32); ob.data.vertices.foreach_get('co', co)
    return co.reshape(-1, 3) + np.array(ob.location)


def edge_pad_rgba(arr, iters=24):
    a = arr[..., 3] > .5
    rgb = arr[..., :3].copy(); filled = a.copy()
    for _ in range(iters):
        acc = np.zeros_like(rgb); cnt = np.zeros(a.shape, np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            sh = np.roll(np.roll(filled, dy, 0), dx, 1)
            acc += np.roll(np.roll(rgb, dy, 0), dx, 1) * sh[..., None]; cnt += sh
        new = (~filled) & (cnt > 0)
        rgb[new] = acc[new] / cnt[new][:, None]; filled |= new
        if filled.all():
            break
    out = arr.copy(); out[..., :3] = np.where(a[..., None], arr[..., :3], rgb)
    return out


IMP_VIEWS = (0., 60., 120.)


def render_impostor(ob, asset_id, tmpdir):
    v = verts_world(ob)
    R = float(np.max(np.hypot(v[:, 0], v[:, 1]))) * 1.03
    zmin, zmax = float(v[:, 2].min()), float(v[:, 2].max()) * 1.02
    W, Hh = 2 * R, zmax - min(zmin, 0)
    tw = 512; th = int(np.clip(round(tw * Hh / W / 4) * 4, 64, 1024))
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = tw, th, 100
    sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1
    setup_render(24, True, 'Standard')
    world(1.0, (.9, .92, .95)); sun(2.0, (math.radians(35), 0, math.radians(20)))
    cam = camera(); cam.data.type = 'ORTHO'; cam.data.ortho_scale = max(W, Hh)
    cam.data.clip_start, cam.data.clip_end = .1, 1000
    only_visible([ob])
    render_translucency(True)
    zc = min(zmin, 0) + Hh / 2
    tiles = []
    for k, az in enumerate(IMP_VIEWS):
        d = np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0])
        look_at(cam, d * (R + 60) + Z * zc, Z * zc)
        path = tmpdir / f'{asset_id}_v{k}.png'
        sc.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(str(path))
        px = np.empty(tw * th * 4, np.float32); im.pixels.foreach_get(px)
        tiles.append(px.reshape(th, tw, 4)); bpy.data.images.remove(im)
    render_translucency(False)
    atlas = edge_pad_rgba(np.concatenate(tiles, axis=1))
    IMP.mkdir(parents=True, exist_ok=True)
    name = f'T_{asset_id}_Impostor_BaseColor.png'
    out = bpy.data.images.new(name, tw * 3, th, alpha=True)
    out.pixels.foreach_set(atlas.ravel()); out.filepath_raw = str(IMP / name); out.file_format = 'PNG'; out.save()
    bpy.data.images.remove(out)
    # LOD3 mesh: three crossed quads, each facing its capture direction
    mb = MB()
    for k, az in enumerate(IMP_VIEWS):
        d = np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0])
        right = nz(np.cross(-d, Z))
        z0 = min(zmin, 0)
        quad = [-right * W / 2 + Z * z0, right * W / 2 + Z * z0, right * W / 2 + Z * (z0 + Hh), -right * W / 2 + Z * (z0 + Hh)]
        ids = [mb.v(q, d, (1., max(0, q[2]) / max(Hh, 1e-3), 0., 1.)) for q in quad]
        uvs = [(k / 3, 0), ((k + 1) / 3, 0), ((k + 1) / 3, 1), (k / 3, 1)]
        mb.f(ids, uvs, 0)
    m = material(f'{asset_id}_Impostor', name, alpha=True, roughness=.9)
    return mb, m, {'atlas': name, 'views_deg': list(IMP_VIEWS), 'tile_px': [tw, th], 'extent_m': [W, Hh], 'lighting': 'baked: soft sky + weak sun (Standard view transform)'}


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------
def export_fbx(ob, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    ob.select_set(True); bpy.context.view_layer.objects.active = ob
    bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types={'MESH'}, apply_unit_scale=True,
                             apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE',
                             use_mesh_modifiers=True, add_leaf_bones=False, bake_anim=False, path_mode='RELATIVE', embed_textures=False,
                             use_custom_props=False, colors_type='LINEAR')
    data = path.read_bytes()
    return {'path': path.relative_to(ROOT).as_posix(), 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}


def tri_count(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def main():
    global COLL
    t_start = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    COLL = bpy.data.collections.new('Vegetation'); bpy.context.scene.collection.children.link(COLL)
    tex_manifest = json.loads((TEX / 'textures_v1.json').read_text(encoding='utf-8'))
    src_prov = json.loads((OUT / '_sources/provenance_v1.json').read_text(encoding='utf-8'))
    src_by_id = {f"{a['source']}:{a['id']}": a for a in src_prov['assets']}
    tex_by_name = {t['name']: t for t in tex_manifest['textures']}
    tmp = PANELS / '_tmp'; tmp.mkdir(parents=True, exist_ok=True)
    records, objects = [], {}
    for sp, variant, sub, i in ASSETS:
        if ONLY and sp not in ONLY:
            continue
        t0 = time.time()
        asset_id = f'{sp}_{variant}'
        lods, mats, meta = build_asset(sp, variant, sub, i)
        rec = {'asset_id': asset_id, 'species': sp, 'variant': variant, 'subtype': sub, 'latin': SPECIES[sp]['latin'],
               'biomes': SPECIES[sp]['biomes'], 'land_use': SPECIES[sp]['land_use'], 'placement': SPECIES[sp].get('placement'),
               'generator': GENERATOR, 'seed': meta['seed'], 'lods': [], 'material_slots': [m.name for m in mats]}
        objs = {}
        for lod, mb in lods.items():
            ob = to_object(mb, f'SM_{asset_id}_LOD{lod}', mats)
            objs[lod] = ob
        v = verts_world(objs[0])
        rec['height_m'] = round(float(v[:, 2].max()), 3)
        rec['crown_diameter_m'] = round(float(max(np.ptp(v[:, 0]), np.ptp(v[:, 1]))), 3)
        rec['bounds_m'] = [v.min(0).round(3).tolist(), v.max(0).round(3).tolist()]
        if DO_IMPOSTOR and sp != 'hay_bale':
            mb3, m3, imp = render_impostor(objs[0], asset_id, tmp)
            objs[3] = to_object(mb3, f'SM_{asset_id}_LOD3', [m3])
            rec['impostor'] = imp
            rec['impostor']['texture'] = {'path': (IMP / imp['atlas']).relative_to(ROOT).as_posix(),
                                          'sha256': hashlib.sha256((IMP / imp['atlas']).read_bytes()).hexdigest()}
        for lod, ob in sorted(objs.items()):
            f = export_fbx(ob, OUT / sp / f'{asset_id}_LOD{lod}.fbx')
            rec['lods'].append({'lod': lod, 'tris': tri_count(ob), 'vertices': len(ob.data.vertices),
                                'kind': 'impostor_billboard_3x' if lod == 3 else 'mesh', 'file': f})
            ob.hide_render = True
        rec['tris_per_lod'] = {f"LOD{l['lod']}": l['tris'] for l in rec['lods']}
        for k in ('cards_lod0', 'cards_lod1', 'cards_lod2', 'branches', 'fronds', 'tris_per_vine_lod0_approx'):
            if k in meta:
                rec[k] = meta[k]
        if 'generator_params' in meta:
            rec['generator_params'] = json.loads(json.dumps(meta['generator_params'], default=str))
        tex = []
        for ts in meta['texture_sets']:
            t = tex_by_name[ts]
            srcs = []
            for s in t['derived_from']:
                key = s.split(' ')[0]
                a = src_by_id.get(key)
                if a:
                    srcs.append({'source': a['source'], 'id': a['id'], 'page': a['page'], 'license': a['license'],
                                 'files': [{'source_url': f['source_url'], 'sha256': f['sha256']} for f in a['files']]})
            tex.append({'texture_set': ts, 'files': t['files'], 'license': t['license'], 'generator': t['generator'], 'sources': srcs})
        rec['textures'] = tex
        rec['build_seconds'] = round(time.time() - t0, 1)
        records.append(rec); objects[asset_id] = objs
        print('TT_VEG', asset_id, rec['tris_per_lod'], rec['height_m'], rec['crown_diameter_m'], rec['build_seconds'], 's', flush=True)
    (OUT / '_build').mkdir(exist_ok=True)
    build_file = OUT / '_build/assets_v1.json'
    all_records = records
    if ONLY and build_file.exists():  # partial rebuild: replace only the regenerated assets, keep catalog order
        old = json.loads(build_file.read_text(encoding='utf-8'))['assets']
        new = {r['asset_id']: r for r in records}
        all_records = [new.pop(r['asset_id'], r) for r in old] + list(new.values())
    build_file.write_text(json.dumps({'generated_utc': datetime.now(timezone.utc).isoformat(), 'blender': bpy.app.version_string,
                                      'partial_rebuild': sorted(ONLY) or None,
                                      'assets': all_records, 'seconds': round(time.time() - t_start, 1)}, indent=2), encoding='utf-8')
    if DO_RENDER:
        render_panels(records, objects)
    print('TT_VEG_DONE', len(records), round(time.time() - t_start, 1))


# ---------------------------------------------------------------------------
# contact sheet panels
# ---------------------------------------------------------------------------
def scale_figures():
    figs = []
    if 'ScalePole' not in bpy.data.objects:
        mb = MB()
        for k in range(4):
            tube(mb, [np.array([0, 0, .5 * k]), np.array([0, 0, .5 * (k + 1)])], [.035, .035], 10, k % 2, cap=(k == 3))
        figs.append(to_object(mb, 'ScalePole', [material('scale_red', color=(.7, .05, .03), roughness=.5), material('scale_white', color=(.9, .9, .9), roughness=.5)]))
        mb = MB()  # simple 1.75 m human mannequin
        body = material('scale_grey', color=(.25, .27, .30), roughness=.6)
        for x in (-.1, .1):
            tube(mb, [np.array([x, 0, 0]), np.array([x, 0, .85])], [.07, .065], 8, 0, cap=False)
        tube(mb, [np.array([0, 0, .82]), np.array([0, 0, 1.42])], [.17, .19], 10, 0, cap=False)
        for x in (-.23, .23):
            tube(mb, [np.array([x, 0, 1.4]), np.array([x * 1.1, 0, .82])], [.05, .04], 6, 0, cap=True)
        sphere(mb, np.array([0, 0, 1.6]), .12, 0, nseg=12, nring=8, hmax=2)
        sphere(mb, np.array([0, 0, 1.42]), .2, 0, nseg=10, nring=4, hmax=2, squash=.35)
        figs.append(to_object(mb, 'ScaleHuman', [body]))
    return bpy.data.objects['ScalePole'], bpy.data.objects['ScaleHuman']


def ground():
    if 'Ground' in bpy.data.objects:
        return bpy.data.objects['Ground']
    me = bpy.data.meshes.new('Ground'); s = 400
    me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new('Ground', me); bpy.context.scene.collection.objects.link(ob)
    me.materials.append(material('ground_white', color=(.82, .82, .80), roughness=.9))
    return ob


def render_row(objs_spacing, path, res=(1600, 900), samples=None, label_gap=1.0):
    """objs_spacing: list of objects; laid out along +X with gaps; scale figures at the left."""
    pole, human = scale_figures()
    g = ground()
    xs = []
    x = 0.0
    widths = []
    for ob in objs_spacing:
        v = verts_world(ob) - np.array(ob.location)
        w = max(np.ptp(v[:, 0]), .3)
        widths.append((v[:, 0].min(), v[:, 0].max()))
    gap = max(.4, .12 * max(b - a for a, b in widths))
    pole.location = (x, 0, 0); human.location = (x + .6, 0, 0)
    x += 1.2 + gap
    for ob, (a, b) in zip(objs_spacing, widths):
        ob.location = (x - a, 0, 0)
        x += (b - a) + gap
    allobjs = list(objs_spacing) + [pole, human, g]
    only_visible(allobjs)
    V = np.concatenate([verts_world(o) for o in objs_spacing + [pole, human]])
    lo, hi = V.min(0), V.max(0)
    center = (lo + hi) / 2
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = res
    setup_render(samples or SAMPLES, False, 'AgX')
    world(.55, (.80, .86, .96)); sun(4.0, (math.radians(45), 0, math.radians(-30)))
    cam = camera(); cam.data.type = 'PERSP'; cam.data.lens = 50; cam.data.sensor_width = 36
    cam.data.clip_start, cam.data.clip_end = .05, 2000
    width, height = hi[0] - lo[0], hi[2] - lo[2]
    hfov = 2 * math.atan(18 / 50); vfov = 2 * math.atan(18 * res[1] / res[0] / 50)
    dist = max(width / 2 / math.tan(hfov / 2), height / 2 / math.tan(vfov / 2)) * 1.12 + (hi[1] - lo[1]) / 2
    el = math.radians(9)
    target = np.array([center[0], 0, height * .48])
    eye = target + np.array([0, -math.cos(el), math.sin(el)]) * dist
    look_at(cam, eye, target)
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    for ob in objs_spacing:
        ob.location = (0, 0, 0)


def render_panels(records, objects):
    PANELS.mkdir(parents=True, exist_ok=True)
    render_translucency(True)
    layout = []
    for sp in SPECIES:
        ids = [r['asset_id'] for r in records if r['species'] == sp]
        if not ids:
            continue
        obs = [objects[a][0] for a in ids]
        p = PANELS / f'{sp}.png'
        render_row(obs, p)
        layout.append({'species': sp, 'panel': p.relative_to(ROOT).as_posix(), 'assets': ids})
        print('TT_VEG_PANEL', sp, flush=True)
    # LOD comparison rows for representative assets
    for aid in ['birch_a', 'oak_a', 'acacia_a', 'palm_coconut_a', 'mangrove_a', 'corn_a']:
        if aid in objects:
            obs = [objects[aid][l] for l in sorted(objects[aid])]
            p = PANELS / f'lods_{aid}.png'
            render_row(obs, p, res=(1600, 800))
            layout.append({'lod_row': aid, 'panel': p.relative_to(ROOT).as_posix()})
            print('TT_VEG_PANEL', 'lods', aid, flush=True)
    pf = OUT / '_build/panels_v1.json'
    if ONLY and pf.exists():  # keep panels of species not re-rendered
        old = json.loads(pf.read_text(encoding='utf-8'))
        keyf = lambda e: e.get('species') or 'lods:' + e.get('lod_row', '')
        new = {keyf(e): e for e in layout}
        layout = [new.pop(keyf(e), e) for e in old] + list(new.values())
    pf.write_text(json.dumps(layout, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
