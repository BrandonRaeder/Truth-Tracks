"""MIT. Blender (headless) generator for industrial v1 meshes (original procedural work, no external assets; CC0-equivalent).

    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup --python tools/industrial_v1_blender.py -- <out_dir> [name ...]

One FBX per mesh (SM_IND_<name>.fbx), metres, Z up, origin at the base centre on the ground unless noted, local +X = facing
direction. Same export axes as tools/street_furniture_v1_blender.py. Material slots are named by role and bound by
tools/author_industrial_v1.py (all patterns are evaluated in world space in the material, so non-uniform instance scale
never stretches corrugation, slats, panel joints or solar cells):
  main / trim       painted surface, per-instance colour PerInstanceCustomData 0-2 / 3-5
  corr_v / corr_h   corrugated sheet (vertical / horizontal ribs), colour CD 0-2
  slat              roll-up door slats (horizontal), colour CD 0-2
  concrete          precast / cast concrete with panel joints, tint CD 0-2
  steel, dark, rubber, porcelain, glass, solar, paint, lamp   fixed or lightly tinted materials
Unit meshes (scaled per instance by tools/industrial_v1.py): box, cyl, cyl_lo, pipe, cone_roof, dome_roof, hopper, chimney,
ring_rail, ladder (1 m tall), sawtooth, barrel, dock_door, dock_shelter, solar_panel, lattice_column (10 m tall),
lattice_beam (10 m long), conveyor (1 m long), greenhouse_roof, marking, glass_box. Others are fixed size.
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
OUT = Path(ARGS[0] if ARGS else 'Saved/AssetStaging/industrial_v1'); OUT.mkdir(parents=True, exist_ok=True)
ONLY = set(ARGS[1:])


class M:
    """bmesh builder with per-face material slots and metre-scale box UVs (UVs are informational: materials are world space)."""

    def __init__(self):
        self.bm = bmesh.new(); self.used = []
        self.uv = self.bm.loops.layers.uv.new('UVMap')

    def slot(self, name):
        if name not in self.used:
            self.used.append(name)
        return self.used.index(name)

    def add_geom(self, verts_faces, slot, matrix=None):
        vs = [self.bm.verts.new(matrix @ Vector(v) if matrix else Vector(v)) for v in verts_faces[0]]
        fs = []
        for f in verts_faces[1]:
            try:
                fs.append(self.bm.faces.new([vs[i] for i in f]))
            except ValueError:
                pass
        self.bm.normal_update()
        si = self.slot(slot)
        for f in fs:
            f.material_index = si
            n = f.normal
            for l in f.loops:
                co = l.vert.co
                if abs(n.z) >= max(abs(n.x), abs(n.y)):
                    l[self.uv].uv = (co.x, co.y)
                elif abs(n.x) >= abs(n.y):
                    l[self.uv].uv = (co.y, co.z)
                else:
                    l[self.uv].uv = (co.x, co.z)
        return fs

    def box(self, sx, sy, sz, cx=0., cy=0., cz=0., slot='main', rot=None):
        x, y, z = sx / 2, sy / 2, sz / 2
        v = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
        f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        mat = Matrix.Translation((cx, cy, cz)) @ (rot or Matrix.Identity(4))
        return self.add_geom((v, f), slot, mat)

    def beam(self, a, b, w, slot='steel', h=None):
        """Square-section member between points a and b."""
        a, b = Vector(a), Vector(b); d = b - a; L = d.length
        if L < 1e-6:
            return
        rot = d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
        self.box(w, h or w, L, slot=slot, rot=Matrix.Translation((a + b) / 2) @ rot)

    def cyl(self, r, h, cx=0., cy=0., z0=0., seg=16, slot='main', r_top=None, caps=True, axis='z', top_slot=None):
        rt = r if r_top is None else r_top
        v = [(r * math.cos(2 * math.pi * k / seg), r * math.sin(2 * math.pi * k / seg), 0.) for k in range(seg)]
        v += [(rt * math.cos(2 * math.pi * k / seg), rt * math.sin(2 * math.pi * k / seg), h) for k in range(seg)]
        rot = Matrix.Identity(4)
        if axis == 'x':
            rot = Matrix.Rotation(math.pi / 2, 4, 'Y')
        elif axis == 'y':
            rot = Matrix.Rotation(-math.pi / 2, 4, 'X')
        mat = Matrix.Translation((cx, cy, z0)) @ rot
        self.add_geom((v, [(k, (k + 1) % seg, seg + (k + 1) % seg, seg + k) for k in range(seg)]), slot, mat)
        if caps:
            self.add_geom((v, [tuple(range(seg - 1, -1, -1))]), top_slot or slot, mat)
            self.add_geom((v, [tuple(range(seg, 2 * seg))]), top_slot or slot, mat)

    def revolve(self, profile, seg=32, slot='main', cx=0., cy=0., close_top=True, close_bottom=False):
        """Surface of revolution of [(r, z), ...] (bottom to top) around Z."""
        n = len(profile); v = []
        for r, z in profile:
            for k in range(seg):
                a = 2 * math.pi * k / seg
                v.append((cx + r * math.cos(a), cy + r * math.sin(a), z))
        f = []
        for i in range(n - 1):
            f += [(i * seg + k, i * seg + (k + 1) % seg, (i + 1) * seg + (k + 1) % seg, (i + 1) * seg + k) for k in range(seg)]
        if close_top and profile[-1][0] > 1e-6:
            f.append(tuple(range((n - 1) * seg, n * seg)))
        if close_bottom and profile[0][0] > 1e-6:
            f.append(tuple(range(seg - 1, -1, -1)))
        self.add_geom((v, f), slot)

    def sweep(self, pts, r, seg=8, slot='steel'):
        P = [Vector(p) for p in pts]; n = len(P)
        tans = [(P[min(n - 1, i + 1)] - P[max(0, i - 1)]).normalized() for i in range(n)]
        up = Vector((0, 0, 1)) if abs(tans[0].z) < .9 else Vector((1, 0, 0))
        nrm = tans[0].cross(up).normalized(); v = []
        for i in range(n):
            t = tans[i]; nrm = (nrm - t * nrm.dot(t)).normalized(); b = t.cross(nrm)
            for k in range(seg):
                a = 2 * math.pi * k / seg
                v.append(tuple(P[i] + (nrm * math.cos(a) + b * math.sin(a)) * r))
        f = []
        for i in range(n - 1):
            f += [(i * seg + k, i * seg + (k + 1) % seg, (i + 1) * seg + (k + 1) % seg, (i + 1) * seg + k) for k in range(seg)]
        self.add_geom((v, f), slot)

    def prism(self, profile_yz, x0, x1, slot='main', cap_slot=None):
        """Extrusion along X of a CCW (seen from +X) polygon in the Y/Z plane."""
        k = len(profile_yz)
        v = [(x0, y, z) for y, z in profile_yz] + [(x1, y, z) for y, z in profile_yz]
        self.add_geom((v, [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]), slot)
        self.add_geom((v, [tuple(range(k - 1, -1, -1))]), cap_slot or slot)
        self.add_geom((v, [tuple(range(k, 2 * k))]), cap_slot or slot)

    def quad(self, a, b, c, d, slot):
        self.add_geom(([a, b, c, d], [(0, 1, 2, 3)]), slot)

    def finish(self, name, smooth_deg=35.):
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
        bpy.ops.export_scene.fbx(filepath=str(OUT / f'SM_IND_{name}.fbx'), use_selection=True, object_types={'MESH'}, apply_unit_scale=True,
                                 apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE',
                                 use_mesh_modifiers=True, add_leaf_bones=False, bake_anim=False, path_mode='STRIP', embed_textures=False)
        tris = sum(len(p.vertices) - 2 for p in me.polygons)
        lo = [min(v.co[i] for v in me.vertices) for i in range(3)]; hi = [max(v.co[i] for v in me.vertices) for i in range(3)]
        bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
        print(f'IND_MESH {name} slots={self.used} tris={tris} lo={[round(x, 3) for x in lo]} hi={[round(x, 3) for x in hi]}', flush=True)


MESHES = {}


def mesh(fn):
    MESHES[fn.__name__] = fn
    return fn


# ------------------------------------------------------------------------------------------------ generic unit shapes
@mesh
def box():
    m = M(); m.box(1, 1, 1, cz=.5); m.finish('box', 10)


@mesh
def box_concrete():
    m = M(); m.box(1, 1, 1, cz=.5, slot='concrete'); m.finish('box_concrete', 10)


@mesh
def box_steel():
    m = M(); m.box(1, 1, 1, cz=.5, slot='steel'); m.finish('box_steel', 10)


@mesh
def box_clad():
    """Unit box clad in trapezoidal sheet (context-ring industrial boxes)."""
    m = M(); m.box(1, 1, 1, cz=.5, slot='corr_v'); m.finish('box_clad', 10)


@mesh
def glass_box():
    """Greenhouse walls (unit): glazing with a thin main-coloured sill band."""
    m = M(); m.box(1, 1, .97, cz=.03 + .97 / 2, slot='glass'); m.box(1.002, 1.002, .03, cz=.015, slot='main'); m.finish('glass_box', 10)


@mesh
def marking():
    """Road paint stripe: 1 m along X, 1 m wide (scaled to ~0.1 m), 1 cm thick, origin at its centre bottom."""
    m = M(); m.box(1, 1, .01, cz=.005, slot='paint'); m.finish('marking', 10)


@mesh
def cyl():
    """Unit vertical cylinder (dia 1 m, height 1 m), 48 segments: tank / silo shells, columns."""
    m = M(); m.cyl(.5, 1, seg=48, slot='corr_h', top_slot='main'); m.finish('cyl', 30)


@mesh
def cyl_plain():
    """Welded steel tank shell: plate courses (horizontal seams every ~2.4 m, world space) on the main colour."""
    m = M(); m.cyl(.5, 1, seg=48, slot='plate', top_slot='main'); m.finish('cyl_plain', 30)


@mesh
def tank_open():
    """Open-top (floating-roof) tank shell: dia 1, height 1, outer plate shell + inner shell (seen from above) + rim plate
    and an outside wind girder at 0.92 height (scaled with the tank; the girder reads at any diameter)."""
    m = M(); seg = 64
    m.revolve([(.5, 0.), (.5, 1.)], seg=seg, slot='plate', close_top=False)
    m.revolve([(.495, 1.), (.495, 0.)], seg=seg, slot='plate', close_top=False)       # inner face (normals inward)
    m.revolve([(.495, 1.), (.5, 1.)], seg=seg, slot='steel', close_top=False)
    m.revolve([(.5, .915), (.512, .918), (.512, .93), (.5, .935)], seg=seg, slot='steel', close_top=False)
    m.finish('tank_open', 30)


@mesh
def rail_segment():
    """Straight guard-rail segment for roof edges / walkways: X length 1 (scaled), top rail 1.1 m, knee rail 0.55 m, toe
    board, one post at x = 0 (keep y / z scale 1)."""
    m = M()
    m.box(1, .045, .045, cx=.5, cz=1.1, slot='steel'); m.box(1, .035, .035, cx=.5, cz=.55, slot='steel')
    m.box(1, .012, .12, cx=.5, cz=.06, slot='steel'); m.box(.05, .05, 1.12, cx=.025, cz=.56, slot='steel')
    m.finish('rail_segment', 20)


@mesh
def stair_flight():
    """Inclined stair flight (tank spiral stairs, platforms): run 1 along X (scaled), rise 1 (scaled), 0.8 m wide toward +Y,
    inner stringer at y = 0, outer stringer + handrail at y = 0.8, steps every 1/12 of the run."""
    m = M()
    # stringers: thin inclined plates (built as quads along the slope)
    for y in (.0, .8):
        m.quad((0, y, -.12), (1, y, .88), (1, y, 1.0), (0, y, 0.), 'steel')
        m.quad((0, y + .015, 0.), (1, y + .015, 1.0), (1, y + .015, .88), (0, y + .015, -.12), 'steel')
    for k in range(12):
        x = (k + .5) / 12
        m.box(1 / 12 * .9, .8, .02, cx=x, cy=.4, cz=x - .02, slot='steel')
    # outer handrail ~1 m above the nosing line
    m.beam((0, .8, 1.0), (1, .8, 2.0), .04, slot='steel')
    for k in range(4):
        x = k / 3
        m.beam((x, .8, x), (x, .8, x + 1.0), .035, slot='steel')
    m.finish('stair_flight', 20)


@mesh
def cyl_concrete():
    m = M(); m.cyl(.5, 1, seg=48, slot='concrete'); m.finish('cyl_concrete', 30)


@mesh
def cyl_lo():
    """Unit 12-segment cylinder for legs, posts, vertical pipes."""
    m = M(); m.cyl(.5, 1, seg=12, slot='steel'); m.finish('cyl_lo', 50)


@mesh
def pipe():
    """Unit horizontal pipe along X (length 1 m centred on the origin, dia 1 m, axis at z = 0)."""
    m = M(); m.cyl(.5, 1, cx=-.5, seg=16, slot='main', axis='x'); m.finish('pipe', 50)


@mesh
def cone_roof():
    """Fixed-roof tank cone: dia 1 (1.02 with the eave lip), rise 1, origin at the eave."""
    m = M(); m.revolve([(.51, -.03), (.51, 0.), (.0, 1.)], seg=48, slot='main', close_bottom=True); m.finish('cone_roof', 30)


@mesh
def dome_roof():
    m = M(); m.revolve([(.505, -.02)] + [(.505 * math.cos(a), math.sin(a)) for a in [i * math.pi / 2 / 8 for i in range(9)]], seg=48,
                       slot='main', close_bottom=True)
    m.finish('dome_roof', 50)


@mesh
def hopper():
    """Elevated silo / bin hopper: dia 1 at the top (z = 1) to a 0.15 outlet at z = 0."""
    m = M(); m.revolve([(.075, 0.), (.5, 1.)], seg=48, slot='main', close_top=False, close_bottom=True); m.finish('hopper', 30)


@mesh
def chimney():
    """Industrial chimney: base dia 1, top dia 0.62, height 1, with a darker crown band and soot lip (scaled per instance)."""
    m = M()
    m.revolve([(.5, 0.), (.31 + .19 * .04, .96)], seg=40, slot='concrete', close_top=False)
    m.revolve([(.31 + .19 * .04, .96), (.318, .965), (.318, 1.), (.29, 1.), (.29, .985)], seg=40, slot='trim', close_top=False)
    m.revolve([(.29, .985), (.2, .98)], seg=40, slot='dark', close_top=True)
    m.finish('chimney', 50)


@mesh
def cooling_tower():
    """Hyperboloid natural-draught cooling tower: base dia 1, throat 0.58 at 0.78 height, top 0.62, height 1, open at the
    top (dark interior) and supported on raker columns (dark gap) at the base."""
    prof = []
    for i in range(17):
        t = i / 16; z = .06 + .94 * t
        # hyperbola through r(.06)=.5, throat r=.29 at z=.78, r(1)=.31
        a, zt = .29, .78
        c = (zt - .06) / math.sqrt((.5 / a) ** 2 - 1)
        r = a * math.sqrt(1 + ((z - zt) / c) ** 2) if z <= zt else a * math.sqrt(1 + ((z - zt) / (c * .45)) ** 2)
        prof.append((min(r, .5), z))
    m = M(); m.revolve(prof, seg=48, slot='concrete', close_top=False)
    inner = [(r - .012, z) for r, z in prof][::-1]
    m.revolve(inner, seg=48, slot='dark', close_top=False)
    for k in range(24):     # raker columns
        a = 2 * math.pi * k / 24
        m.beam((.5 * math.cos(a), .5 * math.sin(a), 0), (.49 * math.cos(a + .08), .49 * math.sin(a + .08), .065), .012, slot='concrete')
    m.cyl(.47, .005, seg=40, slot='dark')
    m.finish('cooling_tower', 50)


@mesh
def ring_rail():
    """Roof-edge handrail ring of a tank: dia 1 (scaled with the tank), rail 1.1 m high (keep z scale 1)."""
    m = M(); seg = 48
    for z in (.55, 1.1):
        m.sweep([(.5 * math.cos(2 * math.pi * k / seg), .5 * math.sin(2 * math.pi * k / seg), z) for k in range(seg + 1)], .02, seg=6)
    for k in range(16):
        a = 2 * math.pi * k / 16
        m.box(.04, .04, 1.1, cx=.5 * math.cos(a), cy=.5 * math.sin(a), cz=.55, slot='steel')
    m.finish('ring_rail', 50)


@mesh
def ladder():
    """Caged ladder, 1 m tall unit (scale z = height), 0.5 m wide, fixed to a wall at x = 0 facing +X."""
    m = M()
    for y in (-.22, .22):
        m.box(.05, .03, 1, cx=.2, cy=y, cz=.5, slot='steel')
    for k in range(4):
        m.box(.02, .44, .02, cx=.2, cz=.125 + k * .25, slot='steel')
    for y in (-.36, 0, .36):      # cage verticals
        m.box(.02, .02, 1, cx=.2 + .55 - abs(y) * .4, cy=y, cz=.5, slot='steel')
    m.finish('ladder', 50)


# ------------------------------------------------------------------------------------------------ building attachments
@mesh
def sawtooth():
    """North-light roof tooth: X length 1 (scaled), glazed vertical face at y = 0 facing -Y, slope from (y 0, z 1) down to
    (y 1, z 0); scale y = tooth pitch, z = tooth height. Glazing strip with mullions on the upper 80 % of the steep face."""
    m = M()
    m.prism([(0., 0.), (1., 0.), (0., 1.)], -.5, .5, slot='corr_v', cap_slot='trim')
    # glass on the steep face, slightly proud of it (the prism face stays behind as the interior)
    m.quad((-.5, -.004, .12), (.5, -.004, .12), (.5, -.004, .96), (-.5, -.004, .96), 'glass')
    m.quad((-.5, -.006, 0.), (.5, -.006, 0.), (.5, -.006, .12), (-.5, -.006, .12), 'trim')
    m.finish('sawtooth', 5)


@mesh
def barrel():
    """Barrel (arched) roof: X length 1, Y span 1 ([-.5, .5]), rise 1 (scaled), circular-segment profile, gable end caps
    (trim) and a thin eave fascia. Origin at the eave line centre."""
    m = M(); seg = 24; prof = []
    for i in range(seg + 1):
        t = -1 + 2 * i / seg   # -1..1 across the span
        prof.append((t * .5, 1 - t * t * .85 - .15 * abs(t) ** 3))
    # surface strips along X
    v = []
    for y, z in prof:
        v += [(-.5, y, z), (.5, y, z)]
    f = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(seg)]
    m.add_geom((v, f), 'corr_v')
    end = [(y, z) for y, z in prof]
    for x, rev in ((-.5, True), (.5, False)):
        pts = [(x, y, z) for y, z in end]
        idx = list(range(len(pts)))
        m.add_geom((pts, [tuple(idx[::-1] if not rev else idx)]), 'trim')
    m.finish('barrel', 15)


@mesh
def dock_door():
    """Sectional / roll-up door: 1 x 1 m panel (scaled to the opening) in the plane x = 0..0.06 facing +X, steel frame
    and a darker bottom seal. Origin at the bottom centre of the opening."""
    m = M()
    m.box(.04, 1, 1, cx=.02, cz=.5, slot='slat')
    m.box(.08, .05, 1.0, cx=.04, cy=-.525, cz=.5, slot='steel'); m.box(.08, .05, 1.0, cx=.04, cy=.525, cz=.5, slot='steel')
    m.box(.08, 1.1, .06, cx=.04, cz=1.03, slot='steel')
    m.box(.05, 1, .04, cx=.045, cz=.02, slot='rubber')
    m.finish('dock_door', 10)


@mesh
def dock_shelter():
    """Loading dock seal/shelter: dark fabric frame around a 1 x 1 opening (scaled), 0.6 m deep (keep x scale 1); origin at
    the bottom centre of the opening on the wall face."""
    m = M()
    m.box(.6, .12, 1.15, cx=.3, cy=-.56, cz=.5, slot='dark'); m.box(.6, .12, 1.15, cx=.3, cy=.56, cz=.5, slot='dark')
    m.box(.6, 1.24, .22, cx=.3, cz=1.04, slot='dark')
    m.finish('dock_shelter', 10)


@mesh
def dock_bumper():
    """Dock leveller lip + two rubber bumpers below a dock door (fixed size, door 3 m wide), origin at the dock floor
    level on the wall face, +X out of the wall."""
    m = M()
    m.box(.35, 2.2, .05, cx=.17, cz=-.03, slot='steel')
    for y in (-1.15, 1.15):
        m.box(.12, .25, .45, cx=.06, cy=y, cz=-.3, slot='rubber')
    m.finish('dock_bumper', 10)


@mesh
def hangar_door():
    """Hangar sliding door leaf set: 1 x 1 (scaled to the door), vertical leaves with ribbed cladding and a top guide."""
    m = M(); n = 6
    for k in range(n):
        y0 = -.5 + k / n
        m.box(.06 + .03 * (k % 2), 1 / n - .004, .97, cx=.03 + .03 * (k % 2), cy=y0 + .5 / n, cz=.485, slot='corr_v')
    m.box(.12, 1.02, .04, cx=.06, cz=.99, slot='steel')
    m.finish('hangar_door', 10)


@mesh
def roof_fan():
    """Mushroom roof exhaust fan / ventilator on a curb, ~1.2 x 1.2 x 1.0 m."""
    m = M(); m.box(1.0, 1.0, .35, cz=.175, slot='main'); m.cyl(.32, .35, z0=.35, seg=20, slot='steel')
    m.revolve([(.62, .72), (.6, .8), (.35, .98), (0., 1.02)], seg=24, slot='steel', close_bottom=False)
    m.revolve([(.2, .72), (.6, .72)], seg=24, slot='dark', close_top=False)
    m.finish('roof_fan', 40)


@mesh
def ridge_vent():
    """Continuous ridge ventilator: X length 1 (scaled), 1.2 m wide, 0.7 m high louvred hood."""
    m = M()
    m.prism([(-.6, 0.), (.6, 0.), (.6, .35), (.3, .7), (-.3, .7), (-.6, .35)], -.5, .5, slot='main', cap_slot='trim')
    for z in (.1, .2, .3):
        m.box(1, 1.24, .02, cz=z, slot='dark')
    m.finish('ridge_vent', 10)


@mesh
def hvac_package():
    """Large packaged rooftop unit (RTU): 2.4 x 6 x 1.5 m cabinet with condenser fans and a louvred side."""
    m = M(); m.box(6., 2.4, 1.4, cz=.75, slot='main'); m.box(6.1, 2.5, .1, cz=.05, slot='steel')
    for x in (-2., 0., 2.):
        m.cyl(.62, .08, cx=x + .6, z0=1.45, seg=24, slot='dark'); m.cyl(.06, .1, cx=x + .6, z0=1.48, seg=8, slot='steel')
    for k in range(7):
        m.box(1.6, .03, .05, cx=-2.0, cy=-1.21, cz=.25 + k * .14, slot='dark')
    m.finish('hvac_package', 30)


# ------------------------------------------------------------------------------------------------ yard / logistics
def _container(m, L, H, W=2.438):
    m.box(L - .3, W - .04, H - .3, cz=H / 2, slot='corr_v')
    for x in (-L / 2 + .08, L / 2 - .08):                 # corner posts
        for y in (-W / 2 + .08, W / 2 - .08):
            m.box(.16, .16, H, cx=x, cy=y, cz=H / 2, slot='trim')
    for z in (.08, H - .08):                              # rails
        for y in (-W / 2 + .08, W / 2 - .08):
            m.box(L, .16, .16, cy=y, cz=z, slot='trim')
        for x in (-L / 2 + .08, L / 2 - .08):
            m.box(.16, W, .16, cx=x, cz=z, slot='trim')
    m.box(L - .3, W - .3, .03, cz=H - .03, slot='corr_v')   # roof
    # doors at +X: two leaves with four locking bars
    for y in (-.6, -.25, .25, .6):
        m.box(.05, .05, H - .4, cx=L / 2 - .03, cy=y, cz=H / 2, slot='steel')
    m.box(.02, W - .3, H - .3, cx=L / 2 - .15, cz=H / 2, slot='trim')


@mesh
def container_20():
    m = M(); _container(m, 6.058, 2.591); m.finish('container_20', 10)


@mesh
def container_40():
    m = M(); _container(m, 12.192, 2.896); m.finish('container_40', 10)


@mesh
def pallet_stack():
    """Stack of wrapped goods on a pallet: 1.2 x 1.0 x 1.35 m."""
    m = M(); m.box(1.2, 1.0, .14, cz=.07, slot='trim')
    for x in (-.5, 0, .5):
        m.box(.1, 1.0, .1, cx=x, cz=.05, slot='trim')
    m.box(1.16, .98, 1.18, cz=.14 + .59, slot='main'); m.finish('pallet_stack', 20)


@mesh
def ibc_tote():
    m = M(); m.box(1.2, 1.0, .15, cz=.075, slot='steel'); m.box(1.1, .95, .95, cz=.15 + .475, slot='trim')
    for x in (-.55, .55):
        for y in (-.47, .47):
            m.box(.03, .03, 1.0, cx=x, cy=y, cz=.6, slot='steel')
    m.box(1.15, 1.0, .03, cz=1.12, slot='steel'); m.finish('ibc_tote', 20)


@mesh
def skip_bin():
    """Open waste skip (container): 3.7 m long, 1.8 m wide base, flared sides, 1.6 m high."""
    m = M()
    prof = [(-.9, 0.), (.9, 0.), (1.05, 1.6), (-1.05, 1.6)]
    m.prism([(y, z) for y, z in prof], -1.5, 1.5, slot='main', cap_slot='main')
    m.box(2.9, 1.95, .05, cz=1.55, slot='dark')   # dark interior / load
    m.finish('skip_bin', 15)


@mesh
def trailer():
    """Semi-trailer van parked at a dock: 13.6 m box body (+X = rear doors), 2.55 m wide, 4.0 m high, three axles, landing legs."""
    m = M(); L = 13.6
    m.box(L, 2.55, 2.75, cz=1.25 + 1.375, slot='main')
    m.box(.04, 2.45, 2.6, cx=L / 2 + .02, cz=2.62, slot='trim')
    m.box(L, 2.3, .25, cz=1.12, slot='steel')
    for x in (L / 2 - 1.6, L / 2 - 2.9, L / 2 - 4.2):
        for y in (-.95, .95):
            m.cyl(.5, .45, cx=x, cy=y + (-.225 if y < 0 else 0) + (.0 if y < 0 else 0), z0=.5, seg=16, slot='rubber', axis='y')
    for y in (-.8, .8):
        m.box(.15, .15, 1.0, cx=-L / 2 + 3.0, cy=y, cz=.5, slot='steel')
    m.finish('trailer', 20)


@mesh
def lot_light():
    """Parking-lot / yard light: 9 m galvanised pole with a flat LED head on a 1 m arm (facing +X)."""
    m = M(); m.cyl(.12, 9., seg=12, slot='steel', r_top=.06); m.box(1.1, .08, .08, cx=.55, cz=8.95, slot='steel')
    m.box(.7, .35, .1, cx=1.15, cz=8.92, slot='steel'); m.box(.6, .28, .01, cx=1.15, cz=8.865, slot='lamp')
    m.cyl(.25, .5, seg=12, slot='concrete', z0=-.2)
    m.finish('lot_light', 30)


@mesh
def wheel_stop():
    m = M(); m.prism([(-.1, 0.), (.1, 0.), (.07, .12), (-.07, .12)], -.9, .9, slot='concrete'); m.finish('wheel_stop', 10)


# ------------------------------------------------------------------------------------------------ fuel / charging
@mesh
def fuel_dispenser():
    """Fuel dispenser: 1.25 x 0.55 x 2.0 m, brand-coloured top (trim), display/nozzle bays on both long faces (+-Y)."""
    m = M(); m.box(1.25, .55, 1.2, cz=.6, slot='main'); m.box(1.25, .5, .55, cz=1.2 + .275, slot='dark')
    m.box(1.3, .58, .25, cz=1.875, slot='trim')
    for y in (-.28, .28):
        m.box(.45, .02, .3, cx=-.25, cy=y * 1.01, cz=1.5, slot='lamp')
        for x in (.15, .35):
            m.box(.08, .1, .25, cx=x, cy=y * 1.1, cz=1.0, slot='rubber')
    m.finish('fuel_dispenser', 20)


@mesh
def ev_charger():
    m = M(); m.box(.5, .3, 1.6, cz=.8, slot='main'); m.box(.52, .32, .18, cz=1.5, slot='trim'); m.box(.3, .02, .22, cy=-.16, cz=1.2, slot='lamp')
    m.box(.7, .5, .15, cz=.075, slot='concrete')
    m.finish('ev_charger', 20)


@mesh
def canopy_lamp():
    """Recessed canopy downlight panel (unit 1 x 1, 2 cm thick, emits downward)."""
    m = M(); m.box(1, 1, .02, cz=-.01, slot='lamp'); m.finish('canopy_lamp', 10)


@mesh
def price_sign():
    """Fuel price pylon: 2.0 m wide, 6.5 m high, two legs, brand panel (trim) and price panel (lamp)."""
    m = M()
    for y in (-.8, .8):
        m.box(.25, .25, 6.5, cy=y, cz=3.25, slot='main')
    m.box(.35, 2.1, 1.6, cz=5.7, slot='trim'); m.box(.36, 1.8, 2.0, cz=3.8, slot='dark')
    for k in range(3):
        m.box(.37, 1.5, .45, cz=3.2 + k * .6, slot='lamp')
    m.finish('price_sign', 20)


# ------------------------------------------------------------------------------------------------ power
@mesh
def transformer():
    """Power transformer (substation / plant): 5 x 3 x 4 m tank with radiator banks, conservator, HV/LV bushings."""
    m = M(); m.box(3.6, 2.2, 2.8, cz=.25 + 1.4, slot='main'); m.box(4.4, 2.8, .25, cz=.125, slot='concrete')
    for side in (-1, 1):
        for k in range(10):
            m.box(.08, .55, 2.2, cx=-1.4 + k * .3, cy=side * (1.1 + .3), cz=.45 + 1.1, slot='main')
        m.box(3.2, .1, .1, cy=side * 1.4, cz=2.6, slot='main'); m.box(3.2, .1, .1, cy=side * 1.4, cz=.45, slot='main')
    m.cyl(.35, 2.6, cx=-1.6 + .1, cy=0, z0=3.4, seg=16, slot='main', axis='x')
    m.box(.2, .2, .4, cx=-1.2, cz=3.2, slot='main')
    for k, y in enumerate((-.65, 0., .65)):      # HV bushings
        for i in range(8):
            m.cyl(.13 if i % 2 else .1, .14, cx=.6, cy=y, z0=3.05 + i * .14, seg=12, slot='porcelain')
        m.cyl(.04, .2, cx=.6, cy=y, z0=4.17, seg=8, slot='steel')
    for y in (-.5, 0., .5):                      # LV bushings
        for i in range(3):
            m.cyl(.09 if i % 2 else .07, .12, cx=1.4, cy=y, z0=3.05 + i * .12, seg=10, slot='porcelain')
    m.finish('transformer', 40)


@mesh
def lattice_column():
    """Substation / conveyor lattice column, 0.6 m square, 10 m tall (scale z = height / 10), braced every 1 m."""
    m = M(); h = .3; H = 10.
    for x in (-h, h):
        for y in (-h, h):
            m.box(.07, .07, H, cx=x, cy=y, cz=H / 2, slot='steel')
    for k in range(10):
        z0, z1 = k, k + 1
        m.beam((-h, -h, z0), (h, -h, z1), .035); m.beam((h, h, z0), (-h, h, z1), .035)
        m.beam((-h, h, z0), (-h, -h, z1), .035); m.beam((h, -h, z0), (h, h, z1), .035)
    m.box(.8, .8, .3, cz=-.1, slot='concrete')
    m.finish('lattice_column', 20)


@mesh
def lattice_beam():
    """Lattice cross beam, 10 m long along X centred on the origin (scale x = span / 10), 0.6 x 0.8 m section."""
    m = M(); L = 10.; w, h = .3, .4
    for y in (-w, w):
        for z in (-h, h):
            m.box(L, .06, .06, cy=y, cz=z, slot='steel')
    for k in range(10):
        x0, x1 = -L / 2 + k, -L / 2 + k + 1
        m.beam((x0, -w, -h), (x1, -w, h), .03); m.beam((x0, w, h), (x1, w, -h), .03)
        m.beam((x0, -w, h), (x1, w, h), .03); m.beam((x0, -w, -h), (x1, w, -h), .03)
    m.finish('lattice_beam', 20)


@mesh
def hv_equipment():
    """Generic outdoor HV bay equipment (breaker / disconnector on a steel stand): 3 x 0.6 x 5.2 m, three phases."""
    m = M()
    for y in (-1.1, 1.1):
        m.box(.2, .2, 2.6, cy=y, cz=1.3, slot='steel')
    m.box(.25, 2.6, .25, cz=2.65, slot='steel')
    for y in (-1., 0., 1.):
        m.box(.5, .4, .5, cy=y, cz=3.0, slot='main')
        for i in range(10):
            m.cyl(.12 if i % 2 else .09, .16, cy=y, z0=3.25 + i * .16, seg=10, slot='porcelain')
        m.cyl(.05, .3, cy=y, z0=4.85, seg=8, slot='steel')
    m.box(.6, 2.8, .3, cz=.15, slot='concrete')
    m.finish('hv_equipment', 40)


@mesh
def switchgear_kiosk():
    """Compact substation / kiosk / control building: 4 x 2.5 x 2.8 m prefab with louvred doors and a shallow roof."""
    m = M(); m.box(4, 2.5, 2.6, cz=1.3, slot='main'); m.box(4.2, 2.7, .2, cz=2.7, slot='trim')
    for x in (-1.2, 0., 1.2):
        m.box(.9, .02, 2.0, cx=x, cy=-1.26, cz=1.1, slot='trim')
        for k in range(5):
            m.box(.7, .03, .04, cx=x, cy=-1.275, cz=.4 + k * .3, slot='dark')
    m.finish('switchgear_kiosk', 20)


@mesh
def solar_panel():
    """Solar module table surface: unit 1 x 1 (X along the row, Y up-slope), 4 cm thick, glass/cell top, aluminium frame
    (trim) and a dark back sheet. Origin at the centre of the panel."""
    m = M(); m.box(1, 1, .02, cz=.01, slot='solar'); m.box(1.0, 1.0, .02, cz=-.01, slot='dark')
    m.finish('solar_panel', 10)


@mesh
def solar_post():
    """Ram-driven pile with a rafter: 1 m tall unit (scale z), 0.12 m section."""
    m = M(); m.box(.12, .12, 1, cz=.5, slot='steel'); m.finish('solar_post', 10)


# ------------------------------------------------------------------------------------------------ cranes / conveyors
@mesh
def crane_sts():
    """Ship-to-shore container gantry crane (generic post-Panamax): rail gauge 30.5 m along Y, legs at y = +-15.25,
    portal 16 m wide along X, lift height ~42 m, boom 65 m outreach toward -Y (water side, local), backreach 20 m.
    Box-girder members (main colour), machinery house, A-frame apex, trolley + cab."""
    m = M(); g = 15.25; px = 8.
    for x in (-px, px):
        for y in (-g, g):
            m.box(1.6, 1.6, 44., cx=x, cy=y, cz=22., slot='main')
            m.box(3.0, 2.0, 1.4, cx=x, cy=y, cz=.7, slot='dark')
        m.box(1.4, 2 * g + 1.6, 2.2, cx=x, cz=12., slot='main')            # sill beams
        m.box(1.4, 2 * g + 1.6, 2.2, cx=x, cz=43., slot='main')            # portal top
    for y in (-g, g):
        m.box(2 * px + 1.6, 1.4, 2.0, cy=y, cz=43., slot='main')
        m.beam((-px, y, 14.), (px, y, 40.), .8, slot='main'); m.beam((px, y, 14.), (-px, y, 40.), .8, slot='main')
    # boom (water side -Y) + girder (land side +Y), at 46 m
    for x in (-3., 3.):
        m.box(1.2, 85., 3.2, cx=x, cy=-g - 65. / 2 + 20. + 10, cz=46., slot='main')
    m.box(7.2, 3., 3.2, cy=-g - 50., cz=46., slot='main')
    # A-frame apex and forestays
    for x in (-3., 3.):
        m.beam((x, -g, 44.), (x * .3, -g + 4, 72.), 1.0, slot='main'); m.beam((x, g, 44.), (x * .3, -g + 4, 72.), 1.0, slot='main')
        m.beam((x * .3, -g + 4, 72.), (x, -g - 45., 47.6), .35, slot='steel')
        m.beam((x * .3, -g + 4, 72.), (x, -g - 20., 47.6), .35, slot='steel')
    m.box(12., 14., 6., cy=g - 4., cz=50.6, slot='trim')                  # machinery house
    m.box(4., 6., 3., cy=-g - 18., cz=43., slot='trim')                   # trolley
    m.box(3., 3., 3.2, cx=2.5, cy=-g - 18., cz=40., slot='lamp')          # cab glazing (lit)
    m.box(3.2, 2.6, 3.0, cx=2.5, cy=-g - 18., cz=40.1, slot='trim')
    m.box(2.6, 12.2, .8, cy=-g - 18., cz=30., slot='steel')               # spreader
    for x in (-1., 1.):                                                     # hoist ropes trolley -> headblock
        for y in (-2.5, 2.5):
            m.beam((x, -g - 18. + y, 41.5), (x * .6, -g - 18. + y * .4, 30.4), .05, slot='dark')
    m.finish('crane_sts', 20)


@mesh
def crane_rtg():
    """Rubber-tyred gantry crane over a 6-wide container block: span 23.5 m along Y (legs at +-11.75), wheelbase 6.4 m
    along X, height 26 m, trolley + cab, diesel house on one sill."""
    m = M(); g = 11.75; px = 3.2
    for x in (-px, px):
        for y in (-g, g):
            m.box(1.0, 1.0, 24., cx=x, cy=y, cz=13., slot='main')
            m.cyl(.65, .7, cx=x, cy=y + .4, z0=.65, seg=16, slot='rubber', axis='y'); m.cyl(.65, .7, cx=x, cy=y - 1.1, z0=.65, seg=16, slot='rubber', axis='y')
    for y in (-g, g):
        m.box(2 * px + 1., 1.4, 1.4, cy=y, cz=1.6, slot='main')                 # sill beams
        m.box(2 * px + 1.2, 1.2, 2.0, cy=y, cz=25.4, slot='main')               # top beams
    for x in (-px, px):
        m.box(1.4, 2 * g + 1.2, 2.2, cx=x, cz=24.5, slot='main')                # girders
    m.box(5.5, 4.5, 2.4, cy=2., cz=26.8, slot='trim')                           # trolley
    m.box(2.2, 2.2, 2.6, cx=3.0, cy=2., cz=22.8, slot='lamp'); m.box(2.3, 2.0, 2.4, cx=3.0, cy=2., cz=22.9, slot='trim')
    m.box(3.5, 2.5, 2.8, cy=g, cz=4.0, slot='trim')                             # e-house
    m.box(2.4, 12.2, .7, cy=2., cz=14., slot='steel')                           # spreader
    for x in (-1., 1.):
        for y in (-1.5, 1.5):
            m.beam((x, 2. + y, 25.6), (x * .6, 2. + y * .5, 14.35), .05, slot='dark')
    m.finish('crane_rtg', 20)


@mesh
def tower_crane_mast():
    """Tower crane mast section, 1.6 m square lattice, 10 m tall unit (scale z), main colour."""
    m = M(); h = .8; H = 10.
    for x in (-h, h):
        for y in (-h, h):
            m.box(.14, .14, H, cx=x, cy=y, cz=H / 2, slot='main')
    for k in range(5):
        z0, z1 = 2 * k, 2 * k + 2
        m.beam((-h, -h, z0), (h, -h, z1), .07, 'main'); m.beam((h, h, z0), (-h, h, z1), .07, 'main')
        m.beam((-h, h, z0), (-h, -h, z1), .07, 'main'); m.beam((h, -h, z0), (h, h, z1), .07, 'main')
    m.finish('tower_crane_mast', 20)


@mesh
def tower_crane_top():
    """Hammerhead tower-crane top on a mast top at z = 0: slewing unit + cab, 50 m triangular jib toward +X, 16 m
    counter-jib with counterweights toward -X, tower head with pendants, trolley and hook block."""
    m = M()
    m.box(2.4, 2.4, 2.0, cz=1.0, slot='main'); m.box(2.0, 1.6, 2.2, cx=1.2, cy=1.4, cz=1.6, slot='trim')
    m.box(1.4, 1.2, 1.4, cx=1.2, cy=1.4, cz=1.6, slot='lamp')
    L, h = 50., 1.6
    for y in (-.6, .6):
        m.box(L, .1, .1, cx=L / 2, cy=y, cz=2.2, slot='main')
    m.box(L, .12, .12, cx=L / 2, cz=2.2 + h, slot='main')
    for k in range(int(L / 2)):
        x0, x1 = 2 * k, 2 * k + 2
        m.beam((x0, -.6, 2.2), (x1, 0, 2.2 + h), .05, 'main'); m.beam((x0, .6, 2.2), (x1, 0, 2.2 + h), .05, 'main')
    m.box(16., 2.0, .5, cx=-8., cz=2.4, slot='main')
    m.box(3.0, 2.2, 2.4, cx=-14., cz=3.6, slot='concrete')                    # counterweights
    m.box(2.0, 1.6, 1.4, cx=-10., cz=3.3, slot='trim')                        # winch house
    for x in (-.6, .6):
        m.beam((x, 0, 2.2), (0, 0, 9.), .12, 'main')
    m.beam((0, 0, 9.), (30., 0, 2.2 + h), .04, 'steel'); m.beam((0, 0, 9.), (-14., 0, 2.8), .04, 'steel')
    m.box(1.6, 1.4, .5, cx=22., cz=1.9, slot='steel')                          # trolley
    m.box(.6, .4, .8, cx=22., cz=-12., slot='trim')                           # hook block
    m.beam((22., 0, 1.7), (22., 0, -11.6), .03, 'steel')
    m.finish('tower_crane_top', 20)


@mesh
def conveyor():
    """Enclosed belt-conveyor gallery: X length 1 (scaled), 2.2 m wide, 2.2 m high, ribbed cladding, walkway floor."""
    m = M(); m.box(1, 2.2, 2.0, cz=1.1, slot='corr_h'); m.box(1, 2.4, .2, cz=.1, slot='steel')
    m.finish('conveyor', 10)


@mesh
def pipe_support():
    """Pipe rack / pipeline support: 1 m tall unit (scale z), T-head 1.6 m wide."""
    m = M(); m.box(.2, .2, 1., cz=.5, slot='steel'); m.box(.25, 1.6, .2, cz=.9, slot='steel'); m.box(.5, .5, .3, cz=.0, slot='concrete')
    m.finish('pipe_support', 10)


@mesh
def water_tower_bowl():
    """Elevated tank: spheroid / bowl, dia 1 at the widest, height 1, origin at the bowl bottom (scaled)."""
    prof = [(.0, 0.)]
    for i in range(1, 13):
        a = -math.pi / 2 + math.pi * i / 12
        prof.append((.5 * math.cos(a), .5 + .5 * math.sin(a) * (1.0 if a < 0 else .7)))
    m = M(); m.revolve(prof, seg=40, slot='main', close_top=False); m.finish('water_tower_bowl', 50)


@mesh
def greenhouse_roof():
    """Venlo greenhouse roof strip: X length 1 (scaled), one span of Y 1 (scaled) with a ridge at the centre, rise 1
    (scaled), glazed with a thin gutter (trim) along both eaves."""
    m = M()
    m.quad((-.5, -.5, 0.), (.5, -.5, 0.), (.5, 0., 1.), (-.5, 0., 1.), 'glass')
    m.quad((-.5, 0., 1.), (.5, 0., 1.), (.5, .5, 0.), (-.5, .5, 0.), 'glass')
    for x, rev in ((-.5, True), (.5, False)):
        pts = [(x, -.5, 0.), (x, .5, 0.), (x, 0., 1.)]
        m.add_geom((pts, [(0, 1, 2) if not rev else (2, 1, 0)]), 'glass')
    for y in (-.5, .5):
        m.box(1, .03, .06, cy=y, cz=-.03, slot='trim')
    m.finish('greenhouse_roof', 5)


if __name__ == '__main__':
    for name, fn in MESHES.items():
        if ONLY and name not in ONLY:
            continue
        fn()
    print('IND_DONE', len(MESHES), flush=True)
