"""MIT. Blender (headless) generator for street furniture v1 meshes (original procedural work, no external assets).

    blender -b --factory-startup --python tools/street_furniture_v1_blender.py -- <out_dir> [name ...]

One FBX per mesh of tools/street_furniture_v1.py MESHES (+ bicycle), metres, Z up, origin at the base centre on the ground,
local +X = facing direction (toward the road / away from the wall / sign face normal). Same export axes as
tools/signal_heads_v2_blender.py. Material slots are named by role; tools/author_street_furniture_v1.py binds them:
  main / trim  per-instance colours (PerInstanceCustomData 0-2 / 3-5)    face   sign atlas cell (CD 6) on UV0 0..1
  glyph        pseudo-text atlas cell (CD 6), background = main, glyphs = trim
  galv, iron, concrete, rubber, soil, plant, glass, panel, reflector  fixed materials
Unit-scaled meshes (scaled natively): sign plates (1 x 1 m face in Y/Z), poles / posts (1 m tall), fascia / blade boxes (1 m cube),
tree grate (1 x 1 m). Plates: back face at x = 0, face at x = +0.02 (+X).
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

ARGS = sys.argv[sys.argv.index('--') + 1:]
OUT = Path(ARGS[0]); OUT.mkdir(parents=True, exist_ok=True)
ONLY = set(ARGS[1:])
SLOTS = ['main', 'trim', 'face', 'glyph', 'galv', 'iron', 'concrete', 'rubber', 'soil', 'plant', 'glass', 'panel', 'reflector']


class M:
    """bmesh builder with per-face material slots and simple metre-scale box UVs."""

    def __init__(self):
        self.bm = bmesh.new(); self.used = []
        self.uv = self.bm.loops.layers.uv.new('UVMap')

    def slot(self, name):
        if name not in self.used:
            self.used.append(name)
        return self.used.index(name)

    def _faces(self, geom_faces, slot, face_uv=None):
        si = self.slot(slot)
        for f in geom_faces:
            f.material_index = si
            n = f.normal
            for l in f.loops:
                co = l.vert.co
                if face_uv is not None:
                    l[self.uv].uv = face_uv(co)
                elif abs(n.z) >= max(abs(n.x), abs(n.y)):
                    l[self.uv].uv = (co.x, co.y)
                elif abs(n.x) >= abs(n.y):
                    l[self.uv].uv = (co.y, co.z)
                else:
                    l[self.uv].uv = (co.x, co.z)

    def add_geom(self, verts_faces, slot, matrix=None, face_uv=None):
        vs = [self.bm.verts.new(matrix @ Vector(v) if matrix else Vector(v)) for v in verts_faces[0]]
        fs = []
        for f in verts_faces[1]:
            try:
                fs.append(self.bm.faces.new([vs[i] for i in f]))
            except ValueError:
                pass
        self.bm.normal_update()                      # windings are authored outward (CCW seen from outside)
        self._faces(fs, slot, face_uv)
        return fs

    def box(self, sx, sy, sz, cx=0., cy=0., cz=0., slot='main', rot=None):
        x, y, z = sx / 2, sy / 2, sz / 2
        v = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
        f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        mat = Matrix.Translation((cx, cy, cz)) @ (rot or Matrix.Identity(4))
        return self.add_geom((v, f), slot, mat)

    def cyl(self, r, h, cx=0., cy=0., z0=0., seg=16, slot='main', r_top=None, caps=True, axis='z'):
        rt = r if r_top is None else r_top
        v = []
        for k in range(seg):
            a = 2 * math.pi * k / seg
            v.append((r * math.cos(a), r * math.sin(a), 0.))
        for k in range(seg):
            a = 2 * math.pi * k / seg
            v.append((rt * math.cos(a), rt * math.sin(a), h))
        f = [(k, (k + 1) % seg, seg + (k + 1) % seg, seg + k) for k in range(seg)]
        if caps:
            f += [tuple(range(seg - 1, -1, -1)), tuple(range(seg, 2 * seg))]
        rot = Matrix.Identity(4)
        if axis == 'x':
            rot = Matrix.Rotation(math.pi / 2, 4, 'Y')
        elif axis == 'y':
            rot = Matrix.Rotation(-math.pi / 2, 4, 'X')
        return self.add_geom((v, f), slot, Matrix.Translation((cx, cy, z0)) @ rot)

    def dome(self, r, cx=0., cy=0., z0=0., seg=16, rings=5, slot='main', flat=1.):
        v = [(0, 0, r * flat)]
        for i in range(1, rings + 1):
            phi = (math.pi / 2) * i / rings
            for k in range(seg):
                a = 2 * math.pi * k / seg
                v.append((r * math.sin(phi) * math.cos(a), r * math.sin(phi) * math.sin(a), r * flat * math.cos(phi)))
        f = [(0, 1 + k, 1 + (k + 1) % seg) for k in range(seg)]
        for i in range(rings - 1):
            b0, b1 = 1 + i * seg, 1 + (i + 1) * seg
            f += [(b0 + k, b1 + k, b1 + (k + 1) % seg, b0 + (k + 1) % seg) for k in range(seg)]
        return self.add_geom((v, f), slot, Matrix.Translation((cx, cy, z0)))

    def sweep(self, pts, r, seg=10, slot='main', closed=False):
        """Tube of radius r along a polyline (parallel-transported frame)."""
        P = [Vector(p) for p in pts]
        n = len(P)
        tans = []
        for i in range(n):
            a = P[max(0, i - 1)]; b = P[min(n - 1, i + 1)]
            tans.append((b - a).normalized())
        up = Vector((0, 0, 1)) if abs(tans[0].z) < .9 else Vector((1, 0, 0))
        nrm = tans[0].cross(up).normalized()
        v = []; frames = []
        for i in range(n):
            t = tans[i]
            nrm = (nrm - t * nrm.dot(t)).normalized()
            bin_ = t.cross(nrm)
            frames.append((nrm.copy(), bin_.copy()))
            for k in range(seg):
                a = 2 * math.pi * k / seg
                v.append(tuple(P[i] + (nrm * math.cos(a) + bin_ * math.sin(a)) * r))
        f = []
        for i in range(n - 1):
            f += [(i * seg + k, i * seg + (k + 1) % seg, (i + 1) * seg + (k + 1) % seg, (i + 1) * seg + k) for k in range(seg)]
        if not closed:
            f += [tuple(range(seg - 1, -1, -1)), tuple(range((n - 1) * seg, n * seg))]
        return self.add_geom((v, f), slot)

    def plate(self, outline, thick=.02, face='face', back='galv', both=False):
        """Extruded 2D outline in the Y/Z plane (unit face, coordinates in [-.5, .5]); +X face carries UV0 0..1."""
        k = len(outline)
        v = [(0., y, z) for y, z in outline] + [(thick, y, z) for y, z in outline]
        uvf = lambda co: (co.y + .5, co.z + .5)  # noqa: E731  (verified in UE: reads left to right, not mirrored)
        self.add_geom((v[:k] + v[k:], [tuple(range(k, 2 * k))]), face, face_uv=uvf)          # front (+X)
        self.add_geom((v, [tuple(range(k - 1, -1, -1))]), face if both else back, face_uv=(lambda co: (.5 - co.y, co.z + .5)) if both else None)
        self.add_geom((v, [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]), back)

    def finish(self, name, smooth_deg=40.):
        me = bpy.data.meshes.new(name)
        bmesh.ops.remove_doubles(self.bm, verts=self.bm.verts, dist=1e-5)
        self.bm.to_mesh(me); self.bm.free()
        ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
        for s in self.used:
            me.materials.append(bpy.data.materials.get(s) or bpy.data.materials.new(s))
        bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
        try:
            bpy.ops.object.shade_smooth_by_angle(angle=math.radians(smooth_deg))
        except Exception:
            bpy.ops.object.shade_flat()
        bpy.ops.export_scene.fbx(filepath=str(OUT / f'SM_SF_{name}.fbx'), use_selection=True, object_types={'MESH'}, apply_unit_scale=True,
                                 apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE',
                                 use_mesh_modifiers=True, add_leaf_bones=False, bake_anim=False, path_mode='STRIP', embed_textures=False)
        tris = sum(len(p.vertices) - 2 for p in me.polygons)
        bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
        print(f'SF_MESH {name} slots={self.used} tris={tris}', flush=True)


def poly(n, r=.5, rot=0.):
    return [(r * math.cos(rot + 2 * math.pi * k / n), r * math.sin(rot + 2 * math.pi * k / n)) for k in range(n)]


def rounded_square(r=.04, half=.5, seg=4):
    out = []
    for cy, cz, a0 in ((half - r, half - r, 0), (-half + r, half - r, 90), (-half + r, -half + r, 180), (half - r, -half + r, 270)):
        for k in range(seg + 1):
            a = math.radians(a0 + 90 * k / seg)
            out.append((cy + r * math.cos(a), cz + r * math.sin(a)))
    return out


# --------------------------------------------------------------------------------------------- definitions
def sign_post():
    m = M(); m.cyl(.03, 1., seg=12, slot='main'); m.dome(.031, z0=1., seg=12, rings=2, slot='main', flat=.4); m.finish('sign_post')


def sign_post_square():
    m = M(); m.box(.05, .05, 1., cz=.5, slot='main')
    for k in range(18):                                     # perforations read as dark dots
        m.box(.052, .012, .012, cz=.05 + k * .052, slot='iron')
    m.finish('sign_post_square', 20)


def plates():
    shapes = {
        'sign_octagon': poly(8, .5 / math.cos(math.pi / 8), math.pi / 8),
        'sign_triangle': [(0, .5), (-.5, -.5 + .0), (.5, -.5)],
        'sign_triangle_down': [(-.5, .5), (0, -.5), (.5, .5)],
        'sign_circle': poly(40, .5),
        'sign_square': rounded_square(.05),
        'sign_diamond': [(0, .5), (-.5, 0), (0, -.5), (.5, 0)],
    }
    for name, outline in shapes.items():
        if ONLY and name not in ONLY:
            continue
        m = M()
        ccw = outline if _area(outline) > 0 else outline[::-1]
        m.plate(ccw); m.finish(name, 20)
    if not ONLY or 'sign_blade' in ONLY:
        m = M(); m.plate(rounded_square(.03)[::1] if _area(rounded_square(.03)) > 0 else rounded_square(.03)[::-1], thick=.012, both=True)
        m.finish('sign_blade', 20)
    if not ONLY or 'sign_wall_plate' in ONLY:
        m = M(); sq = rounded_square(.02); m.plate(sq if _area(sq) > 0 else sq[::-1], thick=.015, back='concrete'); m.finish('sign_wall_plate', 20)


def _area(pts):
    return .5 * sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))


def bins():
    m = M()                                                   # EU litter bin hanging on a post
    m.cyl(.035, 1.05, slot='galv', seg=10); m.dome(.036, z0=1.05, seg=10, rings=2, slot='galv', flat=.5)
    m.cyl(.19, .55, cx=.24, z0=.38, seg=20, slot='main', r_top=.21); m.cyl(.215, .05, cx=.24, z0=.93, seg=20, slot='trim')
    m.box(.06, .08, .06, cx=.06, cz=.85, slot='galv'); m.box(.06, .08, .06, cx=.06, cz=.5, slot='galv')
    m.finish('bin_post')
    m = M()                                                   # drum bin (US / UK)
    m.cyl(.3, .82, seg=24, slot='main'); m.cyl(.315, .06, z0=.0, seg=24, slot='trim')
    for k in range(12):
        a = 2 * math.pi * k / 12; m.box(.03, .03, .78, cx=.3 * math.cos(a), cy=.3 * math.sin(a), cz=.43, slot='main')
    m.dome(.32, z0=.82, seg=24, rings=4, slot='trim', flat=.45)
    m.box(.06, .26, .1, cx=.29, cz=.9, slot='iron')
    m.finish('bin_drum')
    m = M()                                                   # boxed bin with sloped hood
    m.box(.5, .55, .85, cz=.425, slot='main'); m.box(.52, .57, .05, cz=.025, slot='trim')
    m.add_geom(([(-.26, -.29, .85), (.26, -.29, .85), (.26, .29, .85), (-.26, .29, .85), (-.26, -.29, 1.02), (.12, -.29, 1.), (.12, .29, 1.), (-.26, .29, 1.02)],
                [(0, 1, 2, 3), (4, 5, 6, 7), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]), 'trim')
    m.box(.02, .36, .12, cx=.255, cz=.78, slot='iron')
    m.finish('bin_box')
    m = M()                                                   # two recycling boxes (cans / bottles) next to vending machines
    for y in (-.22, .22):
        m.box(.4, .4, .82, cy=y, cz=.41, slot='main'); m.box(.42, .42, .05, cy=y, cz=.845, slot='trim')
        m.cyl(.07, .01, cx=.12, cy=y, z0=.87, seg=16, slot='iron')
        m.box(.01, .3, .2, cx=.2, cy=y, cz=.6, slot='trim')
    m.finish('recycle_pair')


def bollards():
    m = M(); m.cyl(.07, .85, seg=18, slot='main'); m.dome(.07, z0=.85, seg=18, rings=3, slot='main', flat=.5)
    m.cyl(.0715, .06, z0=.68, seg=18, slot='reflector'); m.cyl(.0715, .06, z0=.56, seg=18, slot='reflector')
    m.finish('bollard_steel')
    m = M(); m.cyl(.13, .08, seg=20, slot='main', r_top=.1); m.cyl(.085, .72, z0=.08, seg=20, slot='main', r_top=.07)
    m.cyl(.09, .04, z0=.62, seg=20, slot='trim'); m.cyl(.085, .05, z0=.8, seg=20, slot='main'); m.dome(.08, z0=.85, seg=20, rings=3, slot='main', flat=.8)
    m.finish('bollard_cast')
    m = M(); m.cyl(.2, .55, seg=16, slot='main', r_top=.14); m.dome(.14, z0=.55, seg=16, rings=3, slot='main', flat=.35); m.finish('bollard_stone', 30)
    m = M(); m.cyl(.16, .7, seg=20, slot='main'); m.dome(.16, z0=.7, seg=20, rings=4, slot='main', flat=.5); m.finish('bollard_concrete')


def racks():
    m = M()                                                    # Sheffield hoop in the local XZ plane
    pts = [(-.35, 0, -.05), (-.35, 0, .55)]
    for k in range(1, 12):
        a = math.pi * k / 12; pts.append((-.35 * math.cos(a), 0, .55 + .3 * math.sin(a)))
    pts += [(.35, 0, .55), (.35, 0, -.05)]
    m.sweep(pts, .026, seg=12, slot='main'); m.finish('bike_hoop')
    m = M()                                                    # low front-wheel rail (Japan-style): frame + wheel slot
    m.box(1.2, .06, .04, cz=.04, slot='main'); m.box(1.2, .06, .04, cy=.12, cz=.04, slot='main')
    m.sweep([(-.1, .06, .02), (-.1, .06, .35), (.3, .06, .35)], .015, slot='main')
    m.box(.04, .2, .3, cx=.55, cy=.06, cz=.17, slot='main')
    m.finish('bike_rail')


def hydrants():
    m = M()                                                    # US dry-barrel hydrant
    m.cyl(.17, .05, seg=20, slot='main'); m.cyl(.12, .5, z0=.05, seg=20, slot='main'); m.cyl(.14, .05, z0=.55, seg=20, slot='trim')
    m.dome(.13, z0=.6, seg=20, rings=4, slot='trim', flat=.7); m.cyl(.03, .05, z0=.69, seg=6, slot='trim')
    m.cyl(.07, .12, cx=.1, z0=.38, seg=16, slot='trim', axis='x')
    m.cyl(.045, .1, cy=.1, z0=.42, seg=12, slot='trim', axis='y'); m.cyl(.045, .1, cy=-.2, z0=.42, seg=12, slot='trim', axis='y')
    m.finish('hydrant_us')
    m = M()                                                    # European pillar hydrant
    m.cyl(.13, .06, seg=20, slot='main'); m.cyl(.085, .85, z0=.06, seg=20, slot='main'); m.cyl(.1, .05, z0=.91, seg=20, slot='trim')
    m.dome(.1, z0=.96, seg=20, rings=4, slot='main', flat=.6)
    m.cyl(.04, .09, cy=.07, z0=.6, seg=12, slot='trim', axis='y'); m.cyl(.04, .09, cy=-.16, z0=.6, seg=12, slot='trim', axis='y')
    m.cyl(.055, .1, cx=.07, z0=.45, seg=12, slot='trim', axis='x')
    m.finish('hydrant_eu')


def postboxes():
    m = M()                                                    # US collection box on legs
    for x in (-.2, .2):
        for y in (-.22, .22):
            m.box(.04, .04, .2, cx=x, cy=y, cz=.1, slot='main')
    m.box(.5, .55, .75, cz=.575, slot='main')
    pts = []
    for k in range(13):
        a = math.pi * k / 12; pts.append((.25 * math.cos(a), .25 * math.sin(a)))
    v = [(x, -.275, .95 + z) for x, z in pts] + [(x, .275, .95 + z) for x, z in pts]
    n = len(pts)
    m.add_geom((v, [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)] + [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]), 'main')
    m.box(.04, .34, .1, cx=.26, cz=.98, slot='trim'); m.box(.02, .3, .03, cx=.28, cz=1.02, slot='iron')
    m.finish('postbox_us')
    m = M()                                                    # pillar box
    m.cyl(.3, .08, seg=24, slot='iron'); m.cyl(.26, 1.25, z0=.08, seg=24, slot='main'); m.cyl(.3, .08, z0=1.33, seg=24, slot='main')
    m.dome(.29, z0=1.41, seg=24, rings=4, slot='main', flat=.35); m.box(.06, .28, .04, cx=.25, cz=1.15, slot='iron')
    m.box(.02, .2, .14, cx=.265, cz=.9, slot='trim')
    m.finish('postbox_pillar')
    m = M()                                                    # box on a post
    m.cyl(.04, 1., seg=12, slot='galv')
    m.box(.3, .42, .44, cx=.12, cz=1.2, slot='main')
    m.add_geom(([(-.03, -.22, 1.42), (.29, -.22, 1.42), (.29, .22, 1.42), (-.03, .22, 1.42), (-.03, -.22, 1.5), (.29, -.22, 1.45), (.29, .22, 1.45), (-.03, .22, 1.5)],
                [(0, 1, 2, 3), (4, 5, 6, 7), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]), 'main')
    m.box(.02, .26, .03, cx=.275, cz=1.32, slot='iron'); m.box(.015, .3, .12, cx=.272, cz=1.12, slot='trim')
    m.finish('postbox_post')


def meters():
    m = M(); m.cyl(.045, 1.1, seg=12, slot='main')
    m.box(.2, .24, .32, cz=1.25, slot='main'); m.dome(.12, z0=1.41, seg=14, rings=3, slot='main', flat=.6)
    m.box(.01, .14, .1, cx=.1, cz=1.32, slot='glass'); m.box(.012, .05, .05, cx=.1, cz=1.18, slot='iron')
    m.finish('meter_single')
    m = M(); m.box(.36, .5, 1.5, cz=.75, slot='main'); m.box(.5, .6, .06, cx=.04, cz=1.53, slot='trim')
    m.box(.01, .3, .22, cx=.18, cz=1.2, slot='panel'); m.box(.02, .14, .14, cx=.185, cz=.95, slot='iron'); m.box(.02, .3, .06, cx=.185, cz=.6, slot='iron')
    m.box(.38, .52, .08, cz=.04, slot='concrete')
    m.finish('paystation')


def shelter():
    m = M()                                                    # 3.6 m bus shelter: open toward +X, back wall at x = -0.7
    for x in (-.7, .55):
        for y in (-1.75, 1.75):
            m.box(.08, .08, 2.45, cx=x, cy=y, cz=1.225, slot='main')
    m.box(1.5, 3.7, .08, cx=-.05, cz=2.5, slot='main'); m.box(1.52, 3.72, .03, cx=-.05, cz=2.55, slot='trim')
    m.box(.02, 3.4, 1.9, cx=-.7, cz=1.2, slot='glass')
    m.box(1.15, .02, 1.9, cx=-.1, cy=-1.75, cz=1.2, slot='glass')
    m.box(.12, 1.25, 1.85, cx=-.08, cy=1.75, cz=1.18, slot='main')          # advertising box at the end
    m.box(.01, 1.15, 1.7, cx=-.015, cy=1.75, cz=1.18, slot='panel'); m.box(.01, 1.15, 1.7, cx=-.145, cy=1.75, cz=1.18, slot='panel')
    m.box(.36, 2.0, .04, cx=-.45, cy=-.3, cz=.46, slot='galv')            # bench
    for y in (-1.15, .55):
        m.box(.05, .05, .44, cx=-.45, cy=y, cz=.22, slot='galv')
    m.box(.02, 1.0, .3, cx=.58, cy=0., cz=2.3, slot='trim')                 # fascia strip (route plate area)
    m.finish('shelter', 25)


def boxes():
    m = M()                                                    # newspaper box on a pedestal
    m.box(.06, .3, .3, cz=.15, slot='iron'); m.box(.45, .5, .55, cz=.6, slot='main'); m.box(.47, .52, .05, cz=.9, slot='main')
    m.box(.01, .4, .25, cx=.226, cz=.68, slot='glass'); m.box(.02, .2, .04, cx=.23, cz=.5, slot='trim')
    m.finish('newsbox')
    m = M()                                                    # vending machine (+X front)
    m.box(.72, 1.0, 1.83, cz=.915, slot='main'); m.box(.74, 1.02, .06, cz=.03, slot='iron')
    m.box(.01, .9, .8, cx=.361, cz=1.35, slot='panel')
    for k in range(3):
        m.box(.03, .9, .025, cx=.37, cz=1.03 + k * .27, slot='trim')
    m.box(.02, .2, .35, cx=.37, cy=.32, cz=.82, slot='trim'); m.box(.04, .55, .18, cx=.37, cy=-.15, cz=.25, slot='iron')
    m.box(.01, .52, .15, cx=.39, cy=-.15, cz=.25, slot='glass')
    m.finish('vending', 20)
    m = M()                                                    # utility cabinet
    m.box(.42, 1.02, .1, cz=.05, slot='concrete'); m.box(.38, .98, 1.2, cz=.7, slot='main'); m.box(.44, 1.04, .04, cz=1.32, slot='main')
    m.box(.01, .02, 1.1, cx=.191, cz=.7, slot='iron'); m.box(.012, .06, .14, cx=.192, cy=-.08, cz=.85, slot='trim')
    for k in range(4):
        m.box(.012, .3, .015, cx=.192, cy=.3, cz=1.05 + k * .04, slot='iron')
    m.finish('cabinet', 20)
    m = M()
    m.box(.32, .62, .08, cz=.04, slot='concrete'); m.box(.28, .58, .9, cz=.53, slot='main'); m.box(.32, .62, .03, cz=.995, slot='main')
    m.box(.012, .06, .12, cx=.142, cz=.6, slot='trim')
    m.finish('cabinet_small', 20)


def planters():
    import random
    rnd = random.Random(7)
    m = M()
    m.box(.6, 1.2, .5, cz=.25, slot='main'); m.box(.5, 1.1, .02, cz=.47, slot='soil')
    for k in range(9):
        y = -.45 + k * .11 + rnd.uniform(-.03, .03); x = rnd.uniform(-.12, .12)
        m.dome(.16 + rnd.uniform(0, .06), cx=x, cy=y, z0=.44, seg=8, rings=3, slot='plant', flat=1.6 + rnd.uniform(0, .6))
    m.finish('planter_box', 50)
    m = M()
    m.cyl(.45, .55, seg=28, slot='main', r_top=.5); m.cyl(.44, .02, z0=.5, seg=28, slot='soil')
    for k in range(7):
        a = 2 * math.pi * k / 7; rr = .22
        m.dome(.2 + rnd.uniform(0, .05), cx=rr * math.cos(a), cy=rr * math.sin(a), z0=.48, seg=8, rings=3, slot='plant', flat=1.8 + rnd.uniform(0, .6))
    m.dome(.25, z0=.48, seg=10, rings=3, slot='plant', flat=2.6)
    m.finish('planter_round', 50)


def flats():
    m = M()                                                    # drain grate: frame + bars across, local X along the kerb
    m.box(.9, .45, .012, cz=.006, slot='iron')
    for k in range(11):
        m.box(.035, .38, .012, cx=-.39 + k * .078, cz=.018, slot='iron')
    m.finish('drain_grate', 10)
    m = M()                                                    # tree grate 1 x 1 m with centre opening
    ring_in = .2
    m.box(1., .05, .02, cy=-.475, cz=.01, slot='iron'); m.box(1., .05, .02, cy=.475, cz=.01, slot='iron')
    m.box(.05, .9, .02, cx=-.475, cz=.01, slot='iron'); m.box(.05, .9, .02, cx=.475, cz=.01, slot='iron')
    for rr in (.26, .32, .38, .44):
        n = int(2 * math.pi * rr / .06)
        for k in range(n):
            a = 2 * math.pi * (k + .5 * (rr * 10 % 2)) / n
            x, y = rr * math.cos(a), rr * math.sin(a)
            if abs(x) < .45 and abs(y) < .45:
                m.box(.025, .02, .018, cx=x, cy=y, cz=.009, slot='iron', rot=Matrix.Rotation(a, 4, 'Z'))
    for k in range(16):
        a = 2 * math.pi * k / 16
        m.box(.32, .022, .018, cx=.34 * math.cos(a), cy=.34 * math.sin(a), cz=.009, slot='iron', rot=Matrix.Rotation(a, 4, 'Z'))
    m.cyl(ring_in, .005, seg=24, slot='soil')
    m.finish('tree_grate', 10)
    m = M()                                                    # tactile warning tile 0.6 m with truncated domes
    m.box(.6, .6, .008, cz=.004, slot='main')
    for i in range(6):
        for j in range(6):
            m.cyl(.016, .006, cx=-.25 + i * .1, cy=-.25 + j * .1, z0=.008, seg=8, slot='main', r_top=.011)
    m.finish('tactile_warn', 10)
    m = M()                                                    # guide strip 1.0 m x 0.3 m, bars along X
    m.box(1., .3, .008, cz=.004, slot='main')
    for seg in range(3):
        for b in range(4):
            m.box(.27, .03, .006, cx=-.33 + seg * .333, cy=-.105 + b * .07, cz=.011, slot='main')
    m.finish('tactile_guide', 10)
    m = M(); m.cyl(.14, .012, seg=24, slot='iron'); m.cyl(.11, .004, z0=.012, seg=24, slot='iron', r_top=.1); m.finish('valve_cover', 10)
    m = M(); m.box(.62, .62, .012, cz=.006, slot='iron'); m.box(.56, .56, .004, cz=.014, slot='concrete'); m.finish('utility_lid', 10)


def facade_signs():
    m = M()                                                    # fascia: unit cube, glyph face on +X, frame trim
    uvf = lambda co: (co.y + .5, co.z + .5)  # noqa: E731  (verified in UE: reads left to right, not mirrored)
    v = [(.5, -.5, -.5), (.5, .5, -.5), (.5, .5, .5), (.5, -.5, .5)]
    m.add_geom((v, [(0, 1, 2, 3)]), 'glyph', face_uv=uvf)
    s = .5
    v = [(-s, -s, -s), (s, -s, -s), (s, s, -s), (-s, s, -s), (-s, -s, s), (s, -s, s), (s, s, s), (-s, s, s)]
    m.add_geom((v, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (3, 0, 4, 7)]), 'main')
    m.finish('fascia', 10)
    m = M()                                                    # blade sign: glyph faces on +X and -X, bracket toward -Y (wall side)
    m.add_geom(([(.5, -.5, -.5), (.5, .5, -.5), (.5, .5, .5), (.5, -.5, .5)], [(0, 1, 2, 3)]), 'glyph', face_uv=uvf)
    m.add_geom(([(-.5, .5, -.5), (-.5, -.5, -.5), (-.5, -.5, .5), (-.5, .5, .5)], [(0, 1, 2, 3)]), 'glyph', face_uv=lambda co: (.5 - co.y, co.z + .5))
    m.add_geom((v, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6)]), 'main')
    m.finish('blade_sign', 10)


def poles():
    m = M(); m.cyl(.19, 1., seg=20, slot='main', r_top=.13); m.finish('pole_concrete')
    m = M(); m.cyl(.16, 1., seg=14, slot='main', r_top=.12); m.finish('pole_wood')
    m = M(); m.box(.1, 1.9, .1, slot='main')                 # crossarm centred at the origin, insulators on top
    for y in (-.8, 0., .8):
        m.cyl(.035, .14, cy=y, z0=.05, seg=10, slot='concrete', r_top=.025)
    m.box(.06, .06, .5, cx=0, cy=-.4, cz=-.2, slot='galv', rot=Matrix.Rotation(math.radians(40), 4, 'X'))
    m.finish('crossarm', 20)
    m = M(); m.cyl(.28, .85, seg=20, slot='galv'); m.dome(.28, z0=.85, seg=20, rings=3, slot='galv', flat=.3)
    m.box(.12, .5, .08, cx=-.32, cz=.6, slot='galv'); m.box(.12, .5, .08, cx=-.32, cz=.2, slot='galv')
    for y in (-.12, .12):
        m.cyl(.03, .16, cx=.0, cy=y, z0=.92, seg=8, slot='concrete', r_top=.02)
    m.finish('transformer', 25)


def bicycle():
    m = M()                                                    # generic city bicycle, +X forward, wheels on the ground
    R = .34
    for x in (-.53, .53):
        ring = [(x + R * math.cos(2 * math.pi * k / 28), 0, R + R * math.sin(2 * math.pi * k / 28)) for k in range(29)]
        m.sweep(ring, .018, seg=8, slot='rubber')
        ring2 = [(x + (R - .03) * math.cos(2 * math.pi * k / 28), 0, R + (R - .03) * math.sin(2 * math.pi * k / 28)) for k in range(29)]
        m.sweep(ring2, .008, seg=6, slot='galv')
        for k in range(8):
            a = 2 * math.pi * k / 8
            m.sweep([(x, 0, R), (x + (R - .03) * math.cos(a), 0, R + (R - .03) * math.sin(a))], .0025, seg=4, slot='galv')
        m.cyl(.03, .1, cx=x, cy=-.05, z0=R, seg=10, slot='galv', axis='y')
    bb = (-.02, 0, .3); seat = (-.2, 0, .82); head = (.38, 0, .8)
    for a, b in ((bb, seat), (bb, head), (seat, (.36, 0, .66)), ((-.53, 0, R), bb), ((-.53, 0, R), (-.22, 0, .78)), ((.53, 0, R), head)):
        m.sweep([a, b], .02, seg=8, slot='main')
    m.sweep([(head[0] + .02, 0, head[2]), (head[0] - .02, 0, head[2] + .18)], .018, seg=8, slot='main')
    m.sweep([(head[0] - .08, -.28, .99), (head[0] - .02, 0, .98), (head[0] - .08, .28, .99)], .012, seg=8, slot='iron')
    m.box(.26, .14, .06, cx=-.24, cz=.88, slot='iron')
    m.sweep([(-.2, 0, .82), (-.22, 0, .88)], .015, seg=6, slot='galv')
    m.box(.12, .06, .02, cx=-.02, cz=.3, slot='iron')
    m.sweep([(-.53, .03, .66), (-.15, .03, .66)], .008, slot='main'); m.sweep([(.53, .03, .66), (.15, .03, .66)], .008, slot='main')    # mudguards (simplified)
    m.box(.38, .14, .01, cx=-.6, cz=.7, slot='galv')        # rear rack
    m.finish('bicycle', 30)


GROUPS = [sign_post, sign_post_square, plates, bins, bollards, racks, hydrants, postboxes, meters, shelter, boxes, planters, flats,
          facade_signs, poles, bicycle]

bpy.ops.wm.read_factory_settings(use_empty=True)
for fn in GROUPS:
    fn()
print('SF_BLENDER_DONE', flush=True)
