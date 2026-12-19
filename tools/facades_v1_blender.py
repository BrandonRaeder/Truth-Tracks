"""MIT. Blender (headless) generator for facades v1 meshes (original procedural work, no external assets; CC0-equivalent).

    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup --python tools/facades_v1_blender.py -- <out_dir> [name ...]

One FBX per mesh (SM_FAC_<name>.fbx), metres. Geometry is authored in the Unreal kit frame of /Game/Buildings/Kit
(local X along the wall, +Y OUTWARD from the wall, Z up; the wall plane is y = 0) and mirrored in Y before export because
the FBX import converts Blender's right-handed frame by flipping Y (tools/author_facades_v1.py logs the imported bounds;
wall-mounted meshes must come out with y >= 0 in front of the wall).

Material slots (bound by tools/author_facades_v1.py):
  paint   M_FAC_Paint, per-instance colour/roughness/metal/pattern/weathering (PerInstanceCustomData 0-6)
  rail    M_FAC_Rail, masked vertical bars at world-space spacing (railings, window grilles, fire-escape guards)
  glazing M_FAC_Glazing (interior-mapped reflective pane, 16 custom floats)
  dark / iron / cap   fixed dark plastic grille, black painted steel, concrete chimney cap
Unit meshes (scaled per instance): frame_* (opening 1 x 1, x 0..1, z 0..1, depth absolute), pane, box (wall-anchored,
y 0..1), cbox (centred), cornice (profile y 0..1, z 0..1), pipe, rail (panel 1 x 1), fire_escape (one storey, x span 1,
depth 1, storey height 1), tank_poly / tank_wood / tank_panel (unit diameter / size, height 1), chimney (unit).
Fixed-size meshes (metres): ac_split, ac_window, solar_heater, dish, antenna.
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
OUT = Path(ARGS[0] if ARGS else 'Saved/AssetStaging/facades_v1'); OUT.mkdir(parents=True, exist_ok=True)
ONLY = set(ARGS[1:])
MIRROR_Y = True


class M:
    """bmesh builder with per-face material slots and simple box-projected UVs (frame/pane UVs are set explicitly)."""

    def __init__(self):
        self.bm = bmesh.new(); self.used = []
        self.uv = self.bm.loops.layers.uv.new('UVMap')

    def slot(self, name):
        if name not in self.used:
            self.used.append(name)
        return self.used.index(name)

    def add_geom(self, verts_faces, slot, matrix=None, uvs=None):
        vs = [self.bm.verts.new(matrix @ Vector(v) if matrix else Vector(v)) for v in verts_faces[0]]
        fs = []
        for fi, f in enumerate(verts_faces[1]):
            try:
                fs.append((fi, self.bm.faces.new([vs[i] for i in f])))
            except ValueError:
                pass
        self.bm.normal_update()
        si = self.slot(slot)
        for fi, f in fs:
            f.material_index = si
            n = f.normal
            for k, l in enumerate(f.loops):
                co = l.vert.co
                if uvs is not None:
                    l[self.uv].uv = uvs[verts_faces[1][fi][k]]
                elif abs(n.z) >= max(abs(n.x), abs(n.y)):
                    l[self.uv].uv = (co.x, co.y)
                elif abs(n.x) >= abs(n.y):
                    l[self.uv].uv = (co.y, co.z)
                else:
                    l[self.uv].uv = (co.x, co.z)
        return [f for _, f in fs]

    def box(self, x0, x1, y0, y1, z0, z1, slot='paint'):
        v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        return self.add_geom((v, f), slot)

    def beam(self, a, b, w, slot='iron', h=None):
        a, b = Vector(a), Vector(b); d = b - a; L = d.length
        if L < 1e-6:
            return
        rot = d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
        x, y = w / 2, (h or w) / 2
        v = [(-x, -y, -L / 2), (x, -y, -L / 2), (x, y, -L / 2), (-x, y, -L / 2), (-x, -y, L / 2), (x, -y, L / 2), (x, y, L / 2), (-x, y, L / 2)]
        f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        self.add_geom((v, f), slot, Matrix.Translation((a + b) / 2) @ rot)

    def cyl(self, r, h, cx=0., cy=0., z0=0., seg=16, slot='paint', r_top=None, caps=True, axis='z', top_slot=None):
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

    def revolve(self, profile, seg=24, slot='paint', cx=0., cy=0., close_top=True, close_bottom=False, matrix=None):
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
        self.add_geom((v, f), slot, matrix)

    def prism(self, profile_yz, x0, x1, slot='paint'):
        """Extrusion along X of a polygon in the Y/Z plane (CCW seen from +X)."""
        k = len(profile_yz)
        v = [(x0, y, z) for y, z in profile_yz] + [(x1, y, z) for y, z in profile_yz]
        self.add_geom((v, [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]), slot)
        self.add_geom((v, [tuple(range(k - 1, -1, -1))]), slot)
        self.add_geom((v, [tuple(range(k, 2 * k))]), slot)

    def quad(self, a, b, c, d, slot, uvs=None):
        self.add_geom(([a, b, c, d], [(0, 1, 2, 3)]), slot, uvs=uvs)

    def finish(self, name, smooth_deg=30.):
        me = bpy.data.meshes.new(name)
        bmesh.ops.remove_doubles(self.bm, verts=self.bm.verts, dist=1e-6)
        if MIRROR_Y:
            bmesh.ops.scale(self.bm, vec=(1, -1, 1), verts=self.bm.verts)
            bmesh.ops.reverse_faces(self.bm, faces=self.bm.faces)
        self.bm.normal_update()
        self.bm.to_mesh(me); self.bm.free()
        ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
        for s in self.used:
            me.materials.append(bpy.data.materials.get(s) or bpy.data.materials.new(s))
        bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
        try:
            bpy.ops.object.shade_smooth_by_angle(angle=math.radians(smooth_deg))
        except Exception:
            bpy.ops.object.shade_flat()
        bpy.ops.export_scene.fbx(filepath=str(OUT / f'SM_FAC_{name}.fbx'), use_selection=True, object_types={'MESH'}, apply_unit_scale=True,
                                 apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE',
                                 use_mesh_modifiers=True, add_leaf_bones=False, bake_anim=False, path_mode='STRIP', embed_textures=False)
        tris = sum(len(p.vertices) - 2 for p in me.polygons)
        lo = [min(v.co[i] for v in me.vertices) for i in range(3)]; hi = [max(v.co[i] for v in me.vertices) for i in range(3)]
        bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
        print(f'FAC_MESH {name} slots={self.used} tris={tris} lo={[round(x, 3) for x in lo]} hi={[round(x, 3) for x in hi]}', flush=True)


MESHES = {}


def mesh(fn):
    MESHES[fn.__name__] = fn
    return fn


# ------------------------------------------------------------------------------------------------ window / door frames
# Normalised opening (x 0..1 along the wall, z 0..1 up); depth in metres (not scaled: instance y scale = 1).
# Outer frame face y in [-0.07, 0] (the native code sets the frame origin at the bottom of the reveal); sashes sit 1.5 cm
# behind the outer face. Jamb / head profiles are fractions of the opening (~5 cm on a 1.2 x 1.5 m window).
FX, FZT, FZB = .042, .036, .045
SX, SZ = .028, .026


def outer(m, fx=FX, fzt=FZT, fzb=FZB, y0=-.07, y1=0.):
    m.box(0, fx, y0, y1, 0, 1); m.box(1 - fx, 1, y0, y1, 0, 1)
    m.box(fx, 1 - fx, y0, y1, 1 - fzt, 1); m.box(fx, 1 - fx, y0, y1 + .008, 0, fzb)


def sash(m, x0, x1, z0, z1, y0=-.055, y1=-.015, sx=SX, sz=SZ):
    m.box(x0, x0 + sx, y0, y1, z0, z1); m.box(x1 - sx, x1, y0, y1, z0, z1)
    m.box(x0 + sx, x1 - sx, y0, y1, z1 - sz, z1); m.box(x0 + sx, x1 - sx, y0, y1, z0, z0 + sz)


@mesh
def frame_fixed():
    m = M(); outer(m); sash(m, FX, 1 - FX, FZB, 1 - FZT, sx=.012, sz=.012); m.finish('frame_fixed', 5)


@mesh
def frame_casement():
    """Two side-hung casements with a centre mullion."""
    m = M(); outer(m); w = .034
    m.box(.5 - w / 2, .5 + w / 2, -.07, 0, FZB, 1 - FZT)
    sash(m, FX, .5 - w / 2, FZB, 1 - FZT); sash(m, .5 + w / 2, 1 - FX, FZB, 1 - FZT)
    m.finish('frame_casement', 5)


@mesh
def frame_transom():
    """Fixed / top-hung top light over two casements (European and East-Asian stock)."""
    m = M(); outer(m); w = .034; zt = .72
    m.box(FX, 1 - FX, -.07, 0, zt - .02, zt + .02)
    m.box(.5 - w / 2, .5 + w / 2, -.07, 0, FZB, zt - .02)
    sash(m, FX, .5 - w / 2, FZB, zt - .02); sash(m, .5 + w / 2, 1 - FX, FZB, zt - .02)
    sash(m, FX, 1 - FX, zt + .02, 1 - FZT, sx=.02, sz=.02)
    m.finish('frame_transom', 5)


@mesh
def frame_sash():
    """Double-hung sash: the upper sash sits 2 cm proud of the lower one; meeting rail at mid height."""
    m = M(); outer(m)
    sash(m, FX, 1 - FX, FZB, .52, y0=-.06, y1=-.025, sx=.034, sz=.034)
    sash(m, FX, 1 - FX, .48, 1 - FZT, y0=-.04, y1=-.005, sx=.034, sz=.03)
    m.finish('frame_sash', 5)


@mesh
def frame_ribbon():
    """Three lights (wide modern windows): two mullions, the middle light fixed."""
    m = M(); outer(m, fx=.03); w = .026
    for c in (1 / 3, 2 / 3):
        m.box(c - w / 2, c + w / 2, -.07, 0, FZB, 1 - FZT)
    sash(m, .03, 1 / 3 - w / 2, FZB, 1 - FZT, sx=.02); sash(m, 2 / 3 + w / 2, .97, FZB, 1 - FZT, sx=.02)
    m.finish('frame_ribbon', 5)


def shop(m, n):
    """Storefront: thin aluminium perimeter, transom at 82 %, n lights below it (n - 1 mullions)."""
    fx = .016; zt = .82
    m.box(0, fx, -.08, 0, 0, 1); m.box(1 - fx, 1, -.08, 0, 0, 1); m.box(fx, 1 - fx, -.08, 0, 1 - .02, 1); m.box(fx, 1 - fx, -.08, 0, 0, .03)
    m.box(fx, 1 - fx, -.08, 0, zt - .012, zt + .012)
    for k in range(1, n):
        c = k / n; w = .022 / max(1, n - 1) ** .3
        m.box(c - w / 2, c + w / 2, -.08, 0, .03, zt - .012)
    m.box(fx, 1 - fx, -.07, -.01, .03, .075)       # kick rail


@mesh
def frame_shop1():
    m = M(); shop(m, 1); m.finish('frame_shop1', 5)


@mesh
def frame_shop2():
    m = M(); shop(m, 2); m.finish('frame_shop2', 5)


@mesh
def frame_shop3():
    m = M(); shop(m, 3); m.finish('frame_shop3', 5)


@mesh
def pane():
    """Glazing quad on the wall plane facing +Y; UV0 u = x, v = 1 - z (the kit convention, read by M_FAC_Glazing)."""
    m = M()
    m.quad((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0), 'glazing', uvs=[(0, 1), (0, 0), (1, 0), (1, 1)])   # normal +Y
    m.finish('pane', 5)


@mesh
def streak():
    """Grime / rust streak card (facades v2): quad hanging below its origin (x -0.5..0.5, z -1..0) 6 mm in front of the
    wall, facing +Y; UV u = x + 0.5, v = -z (0 at the top). Drawn with the modulate material M_FAC_Streak."""
    m = M()
    m.quad((-.5, .006, -1.), (-.5, .006, 0.), (.5, .006, 0.), (.5, .006, -1.), 'streak', uvs=[(0, 1), (0, 0), (1, 0), (1, 1)])   # normal +Y
    m.finish('streak', 5)


# ------------------------------------------------------------------------------------------------ generic pieces
@mesh
def box():
    """Wall-anchored unit box: x -0.5..0.5, y 0..1 (outward), z 0..1."""
    m = M(); m.box(-.5, .5, 0, 1, 0, 1); m.finish('box', 5)


@mesh
def cbox():
    """Centred unit box: x, y -0.5..0.5, z 0..1 (roof housings, partitions)."""
    m = M(); m.box(-.5, .5, -.5, .5, 0, 1); m.finish('cbox', 5)


@mesh
def cornice():
    """Classical crowning cornice profile, x -0.5..0.5, projection y 0..1, height z 0..1 (fascia, bed mould, corona, cyma)."""
    prof = [(0, 0), (.22, 0), (.22, .2), (.3, .2), (.3, .28), (.42, .3), (.55, .38), (.66, .5), (.74, .6), (1., .62), (1., .82), (.92, .84),
            (.84, .9), (.76, .96), (.7, 1.), (0, 1.)]
    m = M(); m.prism(prof, -.5, .5); m.finish('cornice', 20)


@mesh
def pipe():
    """Rainwater downpipe: cylinder dia 1 (scaled ~0.09) touching the wall (axis at y = 0.5), z 0..1; brackets every 2 units."""
    m = M(); m.cyl(.5, 1., cy=.5, seg=10, caps=False)
    m.finish('pipe', 50)


@mesh
def rail():
    """Railing / grille panel 1 x 1 (x -0.5..0.5, z 0..1) on y = 0: masked bar panel + top and bottom rails."""
    m = M()
    m.quad((-.5, 0, 0.), (.5, 0, 0.), (.5, 0, 1.), (-.5, 0, 1.), 'rail', uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
    m.quad((.5, 0, 0.), (-.5, 0, 0.), (-.5, 0, 1.), (.5, 0, 1.), 'rail', uvs=[(1, 1), (0, 1), (0, 0), (1, 0)])
    m.box(-.5, .5, -.022, .022, .965, 1.0, 'iron'); m.box(-.5, .5, -.015, .015, .0, .03, 'iron')
    m.finish('rail', 5)


@mesh
def fire_escape():
    """One storey of an exterior fire escape: landing (y 0.05..1) at z 0, guard rails to z 0.32 (~1.05 m on a 3.3 m storey),
    a stair from the landing down to the landing below (z -1) between y 0.55 and 0.95, wall brackets. x span -0.5..0.5."""
    m = M()
    m.box(-.5, .5, .04, 1., -.012, 0., 'iron')                                   # grating landing
    m.quad((-.5, 1., .0), (.5, 1., .0), (.5, 1., .32), (-.5, 1., .32), 'rail', uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
    m.quad((.5, 1., .0), (-.5, 1., .0), (-.5, 1., .32), (.5, 1., .32), 'rail', uvs=[(1, 1), (0, 1), (0, 0), (1, 0)])
    for x in (-.5, .5):
        m.quad((x, .04, 0), (x, 1., 0), (x, 1., .32), (x, .04, .32), 'rail', uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
        m.quad((x, 1., 0), (x, .04, 0), (x, .04, .32), (x, 1., .32), 'rail', uvs=[(1, 1), (0, 1), (0, 0), (1, 0)])
    m.box(-.5, .5, .985, 1.01, .315, .33, 'iron')
    for x in (-.5, .5):
        m.box(x - .006, x + .006, .04, 1.01, .315, .33, 'iron')
    for x in (-.45, 0., .45):                                                      # brackets
        m.beam((x, .05, -.01), (x, .95, -.01), .02, h=.012)
        m.beam((x, .05, -.25), (x, .7, -.01), .015)
    xa, xb = .3, -.38                                                               # stair down to the landing below
    for y in (.56, .94):
        m.beam((xa, y, 0.), (xb, y, -1.), .012, h=.02)
    for k in range(1, 12):
        f = k / 12; x = xa + (xb - xa) * f; z = -f
        m.box(x - .025, x + .025, .56, .94, z - .006, z, 'iron')
    m.beam((xa, .55, .3), (xb, .55, -.7), .008)                                     # stair hand rail
    m.finish('fire_escape', 10)


# ------------------------------------------------------------------------------------------------ wall-mounted equipment
@mesh
def ac_split():
    """Wall-bracket split-AC outdoor unit (0.8 x 0.28 x 0.56 m) 6 cm off the wall: fan grille on the front, louvred side."""
    m = M(); x0, x1, y0, y1, z0, z1 = -.4, .4, .07, .35, 0., .56
    m.box(x0, x1, y0, y1, z0, z1, 'paint')
    c = (-.1, .29); r = .205; seg = 24
    m.cyl(r, .012, cx=c[0], cy=y1, z0=c[1], seg=seg, slot='dark', axis='y')     # recessed fan disc (axis +Y)
    for rr in (.2, .15, .1, .05):
        m.cyl(rr, .006, cx=c[0], cy=y1 + .012, z0=c[1], seg=seg, slot='iron', caps=False, axis='y')
    m.box(-.104, -.096, y1, y1 + .02, .09, .49, 'iron'); m.box(-.3, .1, y1, y1 + .02, .286, .294, 'iron')
    for k in range(9):                                                             # side louvres (right end)
        z = .06 + k * .055
        m.box(.2, .38, y1, y1 + .006, z, z + .02, 'dark')
    for x in (-.3, .3):                                                            # wall brackets
        m.box(x - .015, x + .015, 0., .38, -.035, 0., 'iron')
        m.beam((x, .0, -.32), (x, .33, -.03), .025)
        m.box(x - .015, x + .015, 0., .02, -.34, .0, 'iron')
    m.box(-.01, .01, .07, .12, .1, .14, 'dark')                                     # pipe stub to the wall
    m.beam((-.3, .02, .12), (-.3, .07, .12), .025, 'dark')
    m.finish('ac_split', 15)


@mesh
def ac_window():
    """Through-the-window AC unit (0.66 x 0.6 x 0.42 m), sits on the window sill: 0.38 m outside, 0.22 m inside the pane."""
    m = M(); x0, x1 = -.33, .33
    m.box(x0, x1, -.22, .38, 0., .42, 'paint')
    for k in range(10):
        z = .04 + k * .036
        m.box(x0 + .03, x1 - .03, .38, .386, z, z + .016, 'dark')
    for x in (x0, x1):                                                            # side accordion panels
        m.box(x - .18 if x < 0 else x, x if x < 0 else x + .18, -.24, -.2, 0., .42, 'paint')
    m.beam((-.25, .0, -.35), (-.25, .3, -.02), .02); m.beam((.25, .0, -.35), (.25, .3, -.02), .02)
    m.finish('ac_window', 15)


# ------------------------------------------------------------------------------------------------ roof equipment
@mesh
def tank_poly():
    """Rotomoulded polyethylene water tank: unit diameter, height 1, rib rings, domed top with a lid (origin base centre)."""
    m = M(); seg = 28
    prof = [(.5, 0.), (.5, .06), (.49, .08), (.5, .1)]
    for k in range(5):
        z = .1 + k * .14
        prof += [(.5, z + .1), (.488, z + .12), (.5, z + .14)]
    prof += [(.5, .82), (.46, .9), (.36, .96), (.2, .99), (.12, .995)]
    m.revolve(prof, seg=seg, slot='paint', close_top=False)
    m.cyl(.12, .035, z0=.99, seg=16, slot='paint')
    m.finish('tank_poly', 40)


@mesh
def tank_wood():
    """Timber-stave water tank on a steel frame (dense old North-American cores): unit diameter; stand 0..0.3, staves
    0.3..0.82, conical roof to 1.0 (origin base centre)."""
    m = M(); seg = 24
    for (x, y) in ((-.33, -.33), (.33, -.33), (.33, .33), (-.33, .33)):
        m.beam((x, y, 0.), (x, y, .3), .05)
    for a, b in (((-.33, -.33), (.33, -.33)), ((.33, -.33), (.33, .33)), ((.33, .33), (-.33, .33)), ((-.33, .33), (-.33, -.33))):
        m.beam((*a, .29), (*b, .29), .04, h=.06); m.beam((*a, .02), (*b, .29), .025)
    m.box(-.42, .42, -.42, .42, .29, .31, 'iron')
    m.cyl(.47, .52, z0=.3, seg=seg, slot='paint', caps=False)
    for k in range(5):
        m.cyl(.478, .012, z0=.33 + k * .11, seg=seg, slot='iron', caps=False)
    m.revolve([(.53, .81), (.5, .82), (.0, 1.0)], seg=seg, slot='dark', close_top=False)
    m.box(-.06, .06, -.06, .06, .99, 1.03, 'dark')
    m.finish('tank_wood', 40)


@mesh
def tank_panel():
    """Sectional (FRP / steel panel) water tank on a steel stand: unit box tank z 0.22..1, stand 0..0.22 (origin base centre).
    Panel joints come from M_FAC_Paint pattern 4 (world space)."""
    m = M()
    m.box(-.5, .5, -.5, .5, .22, 1., 'paint')
    for x in (-.45, .45):
        for y in (-.45, .45):
            m.box(x - .03, x + .03, y - .03, y + .03, 0., .22, 'iron')
    for y in (-.45, 0., .45):
        m.box(-.5, .5, y - .025, y + .025, .17, .22, 'iron')
    m.box(-.5, -.47, -.1, .1, .22, 1.06, 'iron')                                    # access ladder rails (stylised)
    m.finish('tank_panel', 10)


@mesh
def solar_heater():
    """Thermosiphon solar water heater (2.0 x 1.9 x 1.45 m): tilted collector facing +Y (equator side), horizontal tank on top."""
    m = M(); tilt = math.radians(40); L = 1.9; W = 2.0
    y0, z0 = .9, .25; y1, z1 = y0 - L * math.cos(tilt), z0 + L * math.sin(tilt)
    nrm = Vector((0, math.sin(tilt), math.cos(tilt)))
    a, b, c, d = Vector((-W / 2, y0, z0)), Vector((W / 2, y0, z0)), Vector((W / 2, y1, z1)), Vector((-W / 2, y1, z1))
    off = nrm * .07
    m.add_geom(([a + off, b + off, c + off, d + off, a, b, c, d], [(3, 2, 1, 0), (4, 5, 6, 7), (1, 5, 4, 0), (2, 6, 5, 1), (3, 7, 6, 2), (0, 4, 7, 3)]), 'dark')
    m.cyl(.24, W + .1, cx=-W / 2 - .05, cy=y1 - .1, z0=z1 + .2, seg=18, slot='paint', axis='x')
    for x in (-W / 2 + .1, W / 2 - .1):
        m.beam((x, y0, 0.), (x, y0, z0), .04); m.beam((x, y1, 0.), (x, y1, z1 + .15), .04)
        m.beam((x, y0, z0), (x, y1, 0.), .03); m.beam((x, y0 + .05, .0), (x, y1 - .1, .0), .04)
    m.finish('solar_heater', 35)


@mesh
def chimney():
    """Masonry chimney stack: unit box body (pattern from M_FAC_Paint: brick / render), concrete cap slab and two pots."""
    m = M()
    m.box(-.5, .5, -.5, .5, 0., .93, 'paint')
    m.box(-.58, .58, -.58, .58, .93, 1., 'cap')
    m.cyl(.13, .14, cx=-.22, z0=1., seg=10, slot='cap', r_top=.11); m.cyl(.13, .14, cx=.22, z0=1., seg=10, slot='cap', r_top=.11)
    m.finish('chimney', 30)


@mesh
def dish():
    """Satellite dish (0.8 m) on a short mast, facing +Y and up 30 deg (origin mast base)."""
    m = M(); r = .4
    prof = [(r * k / 8, .12 * (k / 8) ** 2) for k in range(9)]
    rot = Matrix.Translation((0, .1, .75)) @ Matrix.Rotation(math.radians(-60), 4, 'X')
    m.revolve(prof, seg=20, slot='paint', close_top=False, matrix=rot)
    m.revolve([(r, .12), (r * .98, .118)], seg=20, slot='paint', close_top=True, matrix=rot)
    m.beam((0, 0, 0), (0, 0, .75), .05, 'iron'); m.beam((0, .1, .75), (0, .55, .9), .015, 'iron')
    m.box(-.04, .04, .52, .6, .86, .94, 'dark')
    m.box(-.15, .15, -.15, .15, 0., .03, 'iron')
    m.finish('dish', 40)


@mesh
def antenna():
    """Terrestrial TV antenna: 2.4 m mast with a yagi boom and elements (origin mast base)."""
    m = M()
    m.beam((0, 0, 0), (0, 0, 2.4), .035, 'iron')
    m.beam((0, -.7, 2.15), (0, .9, 2.15), .02, 'iron')
    for k in range(9):
        y = -.6 + k * .18; w = .55 - .03 * k
        m.beam((-w / 2, y, 2.15), (w / 2, y, 2.15), .008, 'iron')
    m.beam((0, 0, 1.6), (.5, 0, 0.02), .01, 'iron'); m.beam((0, 0, 1.6), (-.5, 0, 0.02), .01, 'iron')
    m.finish('antenna', 40)


if __name__ == '__main__':
    for name, fn in MESHES.items():
        if ONLY and name not in ONLY:
            continue
        fn()
    print('FAC_DONE', len(MESHES), flush=True)
