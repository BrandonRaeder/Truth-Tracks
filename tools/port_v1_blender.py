"""MIT. Blender (headless) generator for port v1 meshes (original procedural work, no external assets; CC0-equivalent).

    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup --python tools/port_v1_blender.py -- <out_dir> [name ...]

One FBX per mesh (SM_PORT_<name>.fbx), metres, Z up, origin at the base centre on the ground (on the quay deck for the
quay cranes). Uses the mesh builder and material-slot roles of tools/industrial_v1_blender.py (main / trim / steel / dark /
rubber / lamp / glass), so tools/author_port_v1.py binds the existing /Game/IndustrialV1 material instances.

Local frame of the cranes: X along the rails (along the quay for STS cranes), Y across the rails; for the quay cranes the
water side is local -Y (the boom reaches toward -Y), like industrial_v1 crane_sts.

  sts_working   ship-to-shore container gantry crane, boom lowered (working pose): rail gauge 30.48 m (legs y = +-15.24),
                leg spacing along the quay 18 m, portal / sill at 15 m, boom + girder at 48 m, outreach 62 m beyond the
                waterside rail, backreach 22 m, A-frame apex 82 m, trolley at 38 m outreach with the spreader at 30 m.
  sts_raised    the same crane with the boom luffed up 80 deg about its hinge (idle / boom-up pose): boom tip ~113 m.
  rmg           rail-mounted gantry over a stack block: span 31 m (legs y = +-15.5, scale sy for other spans), height
                27 m, wheelbase 14 m along X, cantilevers 7 m past each rail.
  straddle      straddle carrier (one over three): 9.8 m long (X), 4.9 m wide (Y), 15.2 m high, cab top front.
  light_mast    terminal high-mast floodlight: 35 m tapered pole, 6-lamp crown.
"""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import industrial_v1_blender as ib  # noqa: E402  (its OUT / ONLY come from the same argv after '--')

OUT = Path(ib.ARGS[0] if ib.ARGS else 'Saved/AssetStaging/port_v1'); OUT.mkdir(parents=True, exist_ok=True)
ONLY = ib.ONLY


class P(ib.M):
    def finish(self, name, smooth_deg=25.):
        me = bpy.data.meshes.new(name)
        ib.bmesh.ops.remove_doubles(self.bm, verts=self.bm.verts, dist=1e-5)
        self.bm.to_mesh(me); self.bm.free()
        ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
        for s in self.used:
            me.materials.append(bpy.data.materials.get(s) or bpy.data.materials.new(s))
        bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
        try:
            bpy.ops.object.shade_smooth_by_angle(angle=math.radians(smooth_deg))
        except Exception:
            bpy.ops.object.shade_flat()
        bpy.ops.export_scene.fbx(filepath=str(OUT / f'SM_PORT_{name}.fbx'), use_selection=True, object_types={'MESH'}, apply_unit_scale=True,
                                 apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE',
                                 use_mesh_modifiers=True, add_leaf_bones=False, bake_anim=False, path_mode='STRIP', embed_textures=False)
        tris = sum(len(p.vertices) - 2 for p in me.polygons)
        lo = [min(v.co[i] for v in me.vertices) for i in range(3)]; hi = [max(v.co[i] for v in me.vertices) for i in range(3)]
        bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
        print(f'PORT_MESH {name} slots={self.used} tris={tris} lo={[round(x, 3) for x in lo]} hi={[round(x, 3) for x in hi]}', flush=True)


MESHES = {}


def mesh(fn):
    MESHES[fn.__name__] = fn
    return fn


G = 15.24            # half rail gauge (30.48 m = 100 ft)
LX = 9.0             # half leg spacing along the quay
DECK = 48.0          # boom / girder underside height
HINGE = (-G - 2.0, DECK + 1.6)   # boom hinge (y, z) just waterside of the waterside legs
OUTREACH = 62.0      # boom length beyond the waterside rail
BACK = 22.0          # girder backreach beyond the landside rail
APEX = 82.0


def _truss_beam(m, a, b, w, slot='main'):
    m.beam(a, b, w, slot=slot)


def _sts_base(m):
    """Legs, bogies, sill / portal beams, diagonal bracing, landside girder, machinery house, apex frame."""
    for x in (-LX, LX):
        for y in (-G, G):
            m.box(1.9, 1.9, DECK - 1.0, cx=x, cy=y, cz=(DECK - 1.0) / 2 + 1.0, slot='main')          # leg
            m.box(5.6, 1.6, 1.0, cx=x, cy=y, cz=.5, slot='dark')                                     # bogie frame
            for k in (-2.1, -.7, .7, 2.1):
                m.cyl(.45, .5, cx=x + k, cy=y - .25, z0=.45, seg=12, slot='steel', axis='y')        # wheels
            m.box(2.4, 2.4, 1.2, cx=x, cy=y, cz=1.6, slot='main')                                    # leg shoe
        m.box(1.6, 2 * G + 1.9, 2.6, cx=x, cz=15.0, slot='main')                                    # portal beam (across the rails)
        m.box(1.4, 2 * G + 1.9, 2.0, cx=x, cz=DECK - 1.2, slot='main')                              # upper cross beam
        m.beam((x, -G, 16.5), (x, -G * .25, DECK - 2.2), .9, slot='main')                             # portal knee braces
        m.beam((x, G, 16.5), (x, G * .25, DECK - 2.2), .9, slot='main')
    for y in (-G, G):
        m.box(2 * LX + 1.9, 1.6, 2.2, cy=y, cz=15.0, slot='main')                                   # sill beam (along the quay)
        m.box(2 * LX + 1.9, 1.6, 2.2, cy=y, cz=DECK - 1.2, slot='main')
        m.beam((-LX, y, 16.0), (LX, y, DECK - 2.4), .8, slot='main')                                  # X bracing
        m.beam((LX, y, 16.0), (-LX, y, DECK - 2.4), .8, slot='main')
        m.box(.6, .6, 2.6, cx=-LX - 1.6, cy=y, cz=1.3, slot='trim'); m.box(.6, .6, 2.6, cx=LX + 1.6, cy=y, cz=1.3, slot='trim')  # buffers
    # landside girder (two box girders) from the hinge to the backreach end
    y0, y1 = HINGE[0] + 2.0, G + BACK
    for x in (-3.4, 3.4):
        m.box(1.3, y1 - y0, 3.4, cx=x, cy=(y0 + y1) / 2, cz=DECK + 1.7, slot='main')
    for yy in range(int(y0), int(y1), 6):
        m.box(8.1, .5, .5, cy=yy + .5, cz=DECK + .2, slot='main')
    m.box(13.0, 16.0, 7.5, cy=G + BACK - 9.0, cz=DECK + 3.4 + 3.75, slot='trim')                    # machinery house
    m.box(13.2, 16.2, .4, cy=G + BACK - 9.0, cz=DECK + 3.4 + 7.7, slot='steel')
    # apex A-frame over the waterside legs: front legs rise from the waterside portal, back legs from the landside portal
    ax = 2.2; ay = -G + 3.0
    for x in (-LX, LX):
        xa = math.copysign(ax, x)
        m.beam((x, -G, DECK + .5), (xa, ay, APEX), 1.3, slot='main')
        m.beam((x, G, DECK + .5), (xa, ay, APEX), 1.3, slot='main')
    m.box(2 * ax + 1.3, 2.0, 2.0, cy=ay, cz=APEX, slot='main')
    # backstays apex -> girder end
    for x in (-3.4, 3.4):
        m.beam((math.copysign(ax, x), ay, APEX), (x, G + BACK - 1.0, DECK + 3.2), .45, slot='steel')
    # stairs / elevator tower on one landside leg, walkway rail along the girder
    m.box(2.6, 2.6, DECK - 2, cx=LX + 2.4, cy=G + 2.2, cz=(DECK - 2) / 2, slot='steel')
    for x in (-4.3, 4.3):
        m.box(.08, y1 - y0, .08, cx=x, cy=(y0 + y1) / 2, cz=DECK + 4.5, slot='steel')
    return ax, ay


def _boom(m, ang_deg, trolley_s=None):
    """Boom from the hinge, luffed ang_deg above horizontal toward -Y; forestays from the apex. Returns the boom tip."""
    hy, hz = HINGE; L = OUTREACH + (-G - hy) + 2.0
    a = math.radians(ang_deg); ux, uz = -math.cos(a), math.sin(a)     # direction in the (y, z) plane
    rot = Matrix.Rotation(-a, 4, 'X')    # box long axis (local Y) along the boom direction (-cos a, sin a) in (y, z)
    for x in (-3.4, 3.4):
        c = Vector((x, hy + ux * L / 2, hz + uz * L / 2))
        m.box(1.3, L, 3.2, slot='main', rot=Matrix.Translation(c) @ rot)
    for k in range(1, int(L // 7)):
        s = k * 7.0; c = Vector((0., hy + ux * s, hz + uz * s - 1.4 * math.cos(a)))
        m.box(8.1, .5, .5, slot='main', rot=Matrix.Translation(c) @ rot)
    tip = (hy + ux * L, hz + uz * L)
    m.box(8.4, 2.6, 3.6, slot='trim', rot=Matrix.Translation(Vector((0., tip[0], tip[1]))) @ rot)    # boom tip sheave house
    for x in (-3.4, 3.4):                                                                              # forestays
        apex = (math.copysign(2.2, x), -G + 3.0, APEX)
        for f in (.55, 1.0):
            s = L * f - 1.0
            m.beam(apex, (x, hy + ux * s, hz + uz * s + 1.6), .4, slot='steel')
    if trolley_s is not None:     # trolley + cab + spreader (boom lowered only)
        ty = hy + ux * trolley_s
        m.box(6.0, 7.0, 2.6, cy=ty, cz=hz - 2.0, slot='trim')
        m.box(3.2, 3.0, 3.0, cx=2.6, cy=ty - 1.0, cz=hz - 4.6, slot='lamp')
        m.box(3.4, 2.8, 2.8, cx=2.6, cy=ty - 1.0, cz=hz - 4.55, slot='trim')
        zs = 30.0
        m.box(2.6, 12.2, .9, cy=ty, cz=zs, slot='steel')                    # spreader (40 ft)
        m.box(2.4, 3.0, 1.4, cy=ty, cz=zs + 1.2, slot='trim')               # headblock
        for x in (-1., 1.):
            for y in (-2.8, 2.8):
                m.beam((x, ty + y, hz - 3.4), (x * .6, ty + y * .3, zs + 1.9), .06, slot='dark')
    return tip


@mesh
def sts_working():
    m = P(); _sts_base(m); _boom(m, 0., trolley_s=OUTREACH * .6)
    m.finish('sts_working')


@mesh
def sts_raised():
    m = P(); _sts_base(m)
    # parked trolley over the landside girder (boom up)
    m.box(6.0, 7.0, 2.6, cy=G + 6.0, cz=DECK - .4, slot='trim')
    m.box(2.6, 12.2, .9, cy=G + 6.0, cz=DECK - 6.0, slot='steel')
    _boom(m, 80.)
    m.finish('sts_raised')


@mesh
def rmg():
    """Rail-mounted gantry: span 31 m, height 27 m, wheelbase 14 m, 7 m cantilevers."""
    m = P(); g = 15.5; px = 7.0; H = 27.0; cant = 7.0
    for x in (-px, px):
        for y in (-g, g):
            m.box(1.2, 1.2, H - 2.6, cx=x, cy=y, cz=(H - 2.6) / 2 + 1.2, slot='main')
            m.box(3.6, 1.2, 1.2, cx=x, cy=y, cz=.6, slot='dark')
        m.box(1.5, 2 * (g + cant), 2.4, cx=x, cz=H - 1.2, slot='main')      # main girders
    for y in (-g, g):
        m.box(2 * px + 1.2, 1.3, 1.6, cy=y, cz=1.6, slot='main')            # sill beams
        m.box(2 * px + 1.2, 1.3, 2.0, cy=y, cz=H - 2.2, slot='main')
        m.beam((-px, y, 2.4), (px, y, H - 3.2), .5, slot='main')
    m.box(6.0, 5.0, 2.6, cy=3.0, cz=H + 1.3, slot='trim')                   # trolley
    m.box(2.4, 2.4, 2.6, cx=3.6, cy=3.0, cz=H - 3.4, slot='lamp'); m.box(2.5, 2.2, 2.4, cx=3.6, cy=3.0, cz=H - 3.3, slot='trim')
    m.box(4.0, 3.0, 3.0, cy=g + 2.5, cz=H + 1.5, slot='trim')               # electrical house
    m.box(2.4, 12.2, .7, cy=3.0, cz=15.5, slot='steel')
    for x in (-1., 1.):
        for y in (-1.6, 1.6):
            m.beam((x, 3.0 + y, H), (x * .6, 3.0 + y * .5, 15.9), .05, slot='dark')
    m.finish('rmg')


@mesh
def straddle():
    """Straddle carrier, one-over-three: 9.8 m long, 4.9 m wide, 15.2 m high."""
    m = P(); hx, hy, H = 4.4, 2.05, 15.2
    for x in (-hx, hx):
        for y in (-hy, hy):
            m.box(.75, .75, H - 1.8, cx=x, cy=y, cz=(H - 1.8) / 2 + 1.0, slot='main')
            m.cyl(.62, .55, cx=x, cy=y - .28, z0=.62, seg=14, slot='rubber', axis='y')
    for y in (-hy, hy):
        m.box(2 * hx + .9, .7, 1.0, cy=y, cz=1.3, slot='main')               # wheel beams
        m.box(2 * hx + .9, .7, 1.2, cy=y, cz=H - 1.4, slot='main')           # top beams
        m.beam((-hx, y, 2.0), (hx, y, H - 2.2), .35, slot='main')
    for x in (-hx, hx):
        m.box(.8, 2 * hy + .75, 1.0, cx=x, cz=H - .5, slot='main')           # top cross beams
    m.box(2.2, 1.9, 2.2, cx=hx + .2, cy=-hy + 1.0, cz=H + 1.1, slot='lamp')  # cab glazing
    m.box(2.3, 1.8, 2.0, cx=hx + .2, cy=-hy + 1.0, cz=H + 1.15, slot='trim')
    m.box(3.2, 2.8, 1.4, cx=-hx + 1.4, cy=0., cz=H + .7, slot='trim')        # engine house
    m.box(12.2, 2.5, .6, cz=11.6, slot='steel')                              # spreader (40 ft along X)
    m.finish('straddle')


@mesh
def light_mast():
    """Terminal high mast: 35 m tapered pole, crown ring, 6 floodlights."""
    m = P(); H = 35.0
    m.cyl(.45, H, seg=12, slot='steel', r_top=.18)
    m.cyl(1.4, .5, z0=H - .6, seg=16, slot='steel')
    for k in range(6):
        a = 2 * math.pi * k / 6
        m.box(1.1, .5, .7, cx=1.4 * math.cos(a), cy=1.4 * math.sin(a), cz=H - .9, slot='lamp',
              rot=Matrix.Rotation(a, 4, 'Z') @ Matrix.Rotation(math.radians(-25), 4, 'Y'))
    m.box(1.2, 1.2, .8, cz=.4, slot='steel')
    m.finish('light_mast')


if __name__ == '__main__':
    for name, fn in MESHES.items():
        if ONLY and name not in ONLY:
            continue
        fn()
    print('PORT_DONE', len(MESHES), flush=True)
