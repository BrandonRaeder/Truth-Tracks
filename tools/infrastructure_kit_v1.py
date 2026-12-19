"""MIT. Infrastructure v1 kit: the small set of Nanite unit meshes every generated structure is instanced from.

Original procedural geometry (no third-party models). Units metres, local frame right-handed "ENU-local":
+X = along the member / facing direction, +Y = left, +Z = up (tools/infrastructure_kit_v1_blender.py exports with the
same axes as the street furniture meshes; natively an ENU rotation R becomes the UE quaternion (-x, y, -z, w)).

Unit conventions (instances carry non-uniform scale):
  box        unit cube centred at the origin                      (slabs, caps, blocks)
  beam       unit box x 0..1, y/z centred                         (members between two points: scale = (length, w, h))
  cyl_x      cylinder r 0.5 along x 0..1, 12 sides                (cables, hangers, struts, tubes)
  wire_x     cylinder r 0.5 along x 0..1, 6 sides                 (thin wires: conductors, contact / messenger wires)
  cyl_z      cylinder r 0.5 along z 0..1, 24 sides, base at 0      (piers, poles, shafts)
  frustum_z  truncated cone r 0.5 -> 0.45 along z 0..1, 24 sides   (stacked tapered shafts: turbine towers, chimneys)
  sphere     r 0.5 (lamps, aviation lights, hubs)
Real-size parts (scaled only uniformly or along x):
  rail            UIC60-like profile (0.172 m tall, foot 0.150 m) along x 0..1, base at z = 0
  sleeper_concrete / sleeper_timber   2.6 m long across y, base at z = 0
  insulator       disc string 1 m along -z from the origin (scale z = string length)
  railing_panel   2 m long along x (posts at both ends, top + mid rail), 1.1 m high
  barrier_jersey  4 m long New-Jersey concrete profile along x, 0.81 m high, 0.6 m base
  lamp_bridge     10 m pole with a 2 m outreach arm toward +y and a lens head (slot 'lens')
  wt_nacelle      wind turbine nacelle for a 100 m rotor, yaw bearing at the origin, rotor shaft toward +x
  wt_hub          spinner, r 1.6 m
  wt_blade        blade root at the origin, span 1 m along +z (scale uniformly by blade length)
  boulder         irregular armour stone ~1 m
  lantern         lighthouse lantern room + gallery + cupola for a 4 m tower top ('glass' + 'lens' slots)
  dish            parabolic antenna dish 1 m diameter facing +x
  gate_boom       level-crossing boom 1 m along +x (red/white handled by 'main'/'trim')
Material slots: main (per-instance colour), trim, galv, concrete, cable, ceramic, lens, glass, rubber, timber, steel.
"""
import math

import numpy as np

SLOTS = ('main', 'trim', 'galv', 'concrete', 'cable', 'ceramic', 'lens', 'glass', 'rubber', 'timber', 'steel', 'window', 'under')


class Mesh:
    """Polygon soup with a material slot per face (faces CCW seen from outside)."""

    def __init__(self):
        self.v = []; self.f = []; self.s = []

    def add(self, verts, faces, slot):
        base = len(self.v)
        self.v.extend([tuple(map(float, p)) for p in verts])
        for f in faces:
            self.f.append(tuple(base + i for i in f)); self.s.append(slot)
        return self

    def arrays(self):
        return np.asarray(self.v, float), self.f, self.s

    def bounds(self):
        v = np.asarray(self.v, float)
        return v.min(0), v.max(0)

    def triangles(self):
        return sum(len(f) - 2 for f in self.f)


def _frame(d, up=(0., 0., 1.)):
    d = np.asarray(d, float); d = d / (np.linalg.norm(d) or 1.)
    u = np.asarray(up, float)
    if abs(d @ u) > .98:
        u = np.array([1., 0., 0.]) if abs(d[0]) < .9 else np.array([0., 1., 0.])
    y = np.cross(u, d); y /= np.linalg.norm(y); z = np.cross(d, y)
    return d, y, z


def box(m, size, centre=(0, 0, 0), slot='main', axes=None):
    sx, sy, sz = (np.asarray(size, float) / 2)
    c = np.asarray(centre, float)
    ax = np.eye(3) if axes is None else np.asarray(axes, float)
    pts = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz), (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]
    v = [c + p[0] * ax[0] + p[1] * ax[1] + p[2] * ax[2] for p in pts]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return m.add(v, f, slot)


def member(m, p, q, w, h=None, slot='main', up=(0, 0, 1)):
    """Rectangular member from p to q (section w x h)."""
    p = np.asarray(p, float); q = np.asarray(q, float); L = np.linalg.norm(q - p)
    d, y, z = _frame(q - p, up)
    return box(m, (L, w, h if h is not None else w), (p + q) / 2, slot, (d, y, z))


def ring(r, seg, a0=0.):
    return [(r * math.cos(a0 + 2 * math.pi * k / seg), r * math.sin(a0 + 2 * math.pi * k / seg)) for k in range(seg)]


def tube(m, p, q, r, seg=12, slot='main', r2=None, caps=True):
    p = np.asarray(p, float); q = np.asarray(q, float)
    d, y, z = _frame(q - p)
    r2 = r if r2 is None else r2
    v = [p + a * y + b * z for a, b in ring(r, seg)] + [q + a * y * (r2 / r) + b * z * (r2 / r) for a, b in ring(r, seg)]
    f = [(k, (k + 1) % seg, seg + (k + 1) % seg, seg + k) for k in range(seg)]
    if caps:
        f += [tuple(range(seg - 1, -1, -1)), tuple(range(seg, 2 * seg))]
    return m.add(v, f, slot)


def sphere(m, r, centre=(0, 0, 0), seg=16, rings=8, slot='main', flat=1.):
    c = np.asarray(centre, float)
    v = [c + (0, 0, r * flat)]
    for i in range(1, rings):
        phi = math.pi * i / rings
        for a, b in ring(r * math.sin(phi), seg):
            v.append(c + (a, b, r * flat * math.cos(phi)))
    v.append(c + (0, 0, -r * flat))
    f = [(0, 1 + k, 1 + (k + 1) % seg) for k in range(seg)]
    for i in range(rings - 2):
        b0, b1 = 1 + i * seg, 1 + (i + 1) * seg
        f += [(b0 + k, b1 + k, b1 + (k + 1) % seg, b0 + (k + 1) % seg) for k in range(seg)]
    last = len(v) - 1; b0 = 1 + (rings - 2) * seg
    f += [(b0 + k, last, b0 + (k + 1) % seg) for k in range(seg)]
    return m.add(v, f, slot)


def extrude_x(m, profile, x0, x1, slot='main', caps=True):
    """Prism of a CCW (seen from +x) y/z profile between x0 and x1."""
    n = len(profile)
    v = [(x0, y, z) for y, z in profile] + [(x1, y, z) for y, z in profile]
    # side faces: outward for a CCW profile seen from +x
    f = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
    if caps:
        f += [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    return m.add(v, f, slot)


# ------------------------------------------------------------------ parts
def k_box():
    return box(Mesh(), (1, 1, 1))


def k_beam():
    return box(Mesh(), (1, 1, 1), (.5, 0, 0))


def k_cyl_x(seg=12):
    return tube(Mesh(), (0, 0, 0), (1, 0, 0), .5, seg)


def k_cyl_z():
    return tube(Mesh(), (0, 0, 0), (0, 0, 1), .5, 24)


def k_frustum_z():
    return tube(Mesh(), (0, 0, 0), (0, 0, 1), .5, 24, r2=.45)


def k_sphere():
    return sphere(Mesh(), .5)


RAIL_PROFILE = [(-.075, 0), (.075, 0), (.075, .012), (.012, .03), (.008, .12), (.036, .135), (.036, .172), (-.036, .172),
                (-.036, .135), (-.008, .12), (-.012, .03), (-.075, .012)]


def k_rail():
    m = Mesh(); p = RAIL_PROFILE
    # CCW seen from +x requires y increasing on the bottom: listed foot left->right then up the right side
    extrude_x(m, p, 0., 1., 'steel')
    return m


def k_sleeper_concrete():
    m = Mesh()
    prof = [(-1.3, 0), (1.3, 0), (1.3, .18), (.45, .22), (-.45, .22), (-1.3, .18)]       # y across track, z up
    extrude_x(m, prof, -.14, .14, 'concrete')                                            # sleeper width 0.28 m along x
    return m


def k_sleeper_timber():
    return box(Mesh(), (.25, 2.6, .15), (0, 0, .075), 'timber')


def k_insulator(discs=8):
    m = Mesh()
    tube(m, (0, 0, 0), (0, 0, -1), .02, 8, 'galv')
    for i in range(discs):
        z = -(i + .5) / discs
        tube(m, (0, 0, z + .025), (0, 0, z - .025), .13, 16, 'ceramic')
    return m


def k_railing_panel():
    m = Mesh()
    for x in (0., 2.):
        box(m, (.06, .06, 1.1), (x, 0, .55), 'main')
    member(m, (0, 0, 1.08), (2, 0, 1.08), .06, .05, 'main')
    member(m, (0, 0, .55), (2, 0, .55), .04, .04, 'main')
    member(m, (0, 0, .12), (2, 0, .12), .04, .04, 'main')
    for k in range(1, 10):
        box(m, (.016, .016, .96), (k * .2, 0, .6), 'main')
    return m


def k_barrier_jersey():
    m = Mesh()
    prof = [(-.3, 0), (.3, 0), (.3, .075), (.18, .33), (.075, .81), (-.075, .81), (-.18, .33), (-.3, .075)]
    extrude_x(m, prof, 0., 4., 'concrete')
    return m


def k_lamp_bridge():
    m = Mesh()
    tube(m, (0, 0, 0), (0, 0, 10), .09, 12, 'galv', r2=.06)
    tube(m, (0, 0, 9.8), (0, 1.9, 10.15), .04, 8, 'galv')
    box(m, (.28, .6, .12), (0, 2.15, 10.12), 'galv')
    box(m, (.22, .5, .02), (0, 2.15, 10.05), 'lens')
    return m


def k_wt_nacelle():
    m = Mesh()
    prof = [(-1.9, -1.6), (1.9, -1.6), (1.9, 1.4), (1.2, 2.0), (-1.2, 2.0), (-1.9, 1.4)]   # y/z profile
    extrude_x(m, [(y, z + 1.9) for y, z in prof], -7.5, 3.0, 'main')
    tube(m, (0, 0, -.5), (0, 0, .4), 1.6, 24, 'main')                  # yaw ring
    tube(m, (3.0, 0, 1.9), (4.0, 0, 1.9), .9, 16, 'main')                # shaft housing
    box(m, (.6, .25, .25), (-6.8, 0, 4.25), 'galv')                      # anemometer mast
    return m


def k_wt_hub():
    m = Mesh(); sphere(m, 1.0, (0, 0, 0), 20, 10, 'main')
    # stretch into a spinner (x elongated): scale x vertices
    v = np.asarray(m.v); v[:, 0] = np.where(v[:, 0] > 0, v[:, 0] * 2.2, v[:, 0] * .8); m.v = [tuple(p) for p in v]
    return m


def k_wt_blade(stations=16, seg=14):
    """Blade span 0..1 along +z; chord along x (leading edge -x toward the wind? rotor faces +x: leading edge toward +y
    for rotation about +x). Section: thick ellipse root -> thin airfoil; twist 15 deg -> 0."""
    m = Mesh(); rings_ = []
    for i in range(stations + 1):
        t = i / stations
        z = t
        if t < .05:
            chord, thick = .035, .035
        else:
            chord = .08 * (1 - t) ** .6 * (1 if t > .2 else .6 + 2 * t) + .012
            thick = chord * (.4 - .28 * min(1, t / .5))
        tw = math.radians(15 * (1 - t))
        pts = []
        for k in range(seg):
            a = 2 * math.pi * k / seg
            cx = .5 * chord * math.cos(a); cy = .5 * thick * math.sin(a) * (1 + .25 * math.cos(a))
            # chord lies along y (in the rotor plane), thickness along x (toward the wind)
            y, x = cx, cy
            pts.append((x * math.cos(tw) - y * math.sin(tw), x * math.sin(tw) + y * math.cos(tw), z))
        rings_.append(pts[::-1])                      # CCW seen from +z (outward faces with the tube winding)
    v = [p for r in rings_ for p in r]
    f = []
    for i in range(stations):
        a, b = i * seg, (i + 1) * seg
        f += [(a + k, a + (k + 1) % seg, b + (k + 1) % seg, b + k) for k in range(seg)]
    f += [tuple(range(seg - 1, -1, -1)), tuple(range(stations * seg, (stations + 1) * seg))]
    m.add(v, f, 'main')
    return m


def k_boulder(seed=3):
    rng = np.random.default_rng(seed)
    m = Mesh(); sphere(m, .5, (0, 0, 0), 10, 6, 'concrete')
    v = np.asarray(m.v); n = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    r = .5 * (1 + .22 * rng.standard_normal(len(v))); r = np.clip(r, .32, .7)
    v = n * r[:, None] * np.array([1.15, 1.0, .75]); m.v = [tuple(p) for p in v]
    return m


def k_lantern():
    m = Mesh()
    tube(m, (0, 0, 0), (0, 0, .25), 2.6, 24, 'main')                  # gallery deck
    for k in range(16):                                                # gallery railing posts
        a = 2 * math.pi * k / 16
        box(m, (.05, .05, 1.0), (2.5 * math.cos(a), 2.5 * math.sin(a), .75), 'galv')
    tube(m, (0, 0, 1.2), (0, 0, 1.25), 2.5, 24, 'galv', caps=False)
    tube(m, (0, 0, .25), (0, 0, .9), 1.55, 16, 'main')                 # lantern base
    tube(m, (0, 0, .9), (0, 0, 3.0), 1.45, 16, 'glass')                # glazing
    tube(m, (0, 0, 1.4), (0, 0, 2.4), .45, 12, 'lens')                 # optic
    tube(m, (0, 0, 3.0), (0, 0, 3.9), 1.65, 16, 'trim', r2=.2)         # cupola
    sphere(m, .25, (0, 0, 4.05), 10, 6, 'trim')
    return m


def k_dish():
    m = Mesh(); seg = 20; rs = 5
    v = [(0., 0., 0.)]
    for i in range(1, rs + 1):
        r = .5 * i / rs; x = -.25 * (r / .5) ** 2
        for a, b in ring(r, seg):
            v.append((x, a, b))
    f = [(0, 1 + (k + 1) % seg, 1 + k) for k in range(seg)]
    for i in range(rs - 1):
        b0, b1 = 1 + i * seg, 1 + (i + 1) * seg
        f += [(b0 + k, b0 + (k + 1) % seg, b1 + (k + 1) % seg, b1 + k) for k in range(seg)]
    m.add(v, f, 'main')
    # back faces (two-sided by duplication, reversed)
    m.add(v, [tuple(reversed(x)) for x in f], 'main')
    tube(m, (-.25, 0, 0), (-.5, 0, 0), .05, 8, 'galv')
    return m


def k_gate_boom():
    m = Mesh()
    for k in range(10):
        member(m, (k * .1, 0, 0), ((k + 1) * .1, 0, 0), .05, .08, 'main' if k % 2 == 0 else 'trim')
    return m


KIT = {
    'box': k_box, 'beam': k_beam, 'cyl_x': k_cyl_x, 'wire_x': lambda: k_cyl_x(6), 'cyl_z': k_cyl_z, 'frustum_z': k_frustum_z,
    'sphere': k_sphere, 'rail': k_rail, 'sleeper_concrete': k_sleeper_concrete, 'sleeper_timber': k_sleeper_timber,
    'insulator': k_insulator, 'railing_panel': k_railing_panel, 'barrier_jersey': k_barrier_jersey, 'lamp_bridge': k_lamp_bridge,
    'wt_nacelle': k_wt_nacelle, 'wt_hub': k_wt_hub, 'wt_blade': k_wt_blade, 'boulder': k_boulder, 'lantern': k_lantern,
    'dish': k_dish, 'gate_boom': k_gate_boom,
}
# primary slot per part (exported as material slot "main": the native role material replaces it); default = first slot
PRIMARY = {'rail': 'steel', 'sleeper_concrete': 'concrete', 'sleeper_timber': 'timber', 'insulator': 'ceramic', 'barrier_jersey': 'concrete',
           'lamp_bridge': 'galv', 'boulder': 'concrete', 'lantern': 'main', 'gate_boom': 'main', 'dish': 'main'}
# parts whose lens/glass slots must stay out of Nanite (translucent glass)
NOT_NANITE = {'lantern'}
# cull distances (m) by part; structures default 0 = never culled
CULL_M = {'sleeper_concrete': 1800., 'sleeper_timber': 1800., 'railing_panel': 2500., 'insulator': 3000., 'gate_boom': 1500.,
          'boulder': 4000., 'lamp_bridge': 6000.}


def build(name):
    return KIT[name]()


def manifest():
    rows = {}
    for name in KIT:
        m = build(name); lo, hi = m.bounds()
        rows[name] = dict(triangles=m.triangles(), slots=sorted(set(m.s), key=SLOTS.index), bounds_m=[lo.round(4).tolist(), hi.round(4).tolist()],
                          nanite=name not in NOT_NANITE, cull_m=CULL_M.get(name, 0.))
    return rows


if __name__ == '__main__':
    import json
    print(json.dumps(manifest(), indent=1))


# ------------------------------------------------------------------ rolling stock (origin = car centre on the rail top,
# +x forward, real size; bogies / wheels / underframe in slot 'under', glazing 'window', doors / stripes 'trim')
CARS = {
    # name: (length, width, roof height above rail, body floor, window band (z0, z1) or None, doors per side, cab ends, kind)
    'car_emu': (25.9, 3.1, 4.1, 1.15, (1.9, 2.8), 2, 1, 'passenger'),
    'car_coach': (25.9, 3.1, 4.1, 1.15, (1.9, 2.8), 2, 0, 'passenger'),
    'car_metro': (19.0, 2.9, 3.7, 1.05, (1.7, 2.6), 3, 1, 'passenger'),
    'car_lrv': (13.5, 2.65, 3.5, .45, (1.2, 2.6), 2, 1, 'passenger'),
    'car_tram': (9.0, 2.4, 3.4, .35, (1.1, 2.5), 1, 1, 'passenger'),
    'car_loco_electric': (19.5, 3.0, 4.3, 1.3, (2.6, 3.2), 0, 2, 'loco'),
    'car_loco_diesel': (22.0, 3.1, 4.6, 1.4, (2.9, 3.6), 0, 2, 'loco'),
    'car_boxcar': (17.4, 3.1, 4.6, 1.3, None, 1, 0, 'freight'),
    'car_hopper': (16.2, 3.1, 4.2, 1.2, None, 0, 0, 'hopper'),
    'car_tank': (18.0, 3.0, 4.4, 1.2, None, 0, 0, 'tank'),
    'car_flat_container': (18.6, 2.9, 4.0, 1.2, None, 0, 0, 'container'),
}


def k_car(name):
    L, W, H, floor, band, doors, cabs, kind = CARS[name]
    m = Mesh(); hl = L / 2
    # bogies: frames + 2 wheelsets each (wheel radius 0.46, gauge-free: shown at 1.5 m)
    bc = hl - (3.2 if L > 15 else 1.8)
    for x in (bc, -bc) if L > 10 else (0.,):
        box(m, (2.6, 2.2, .45), (x, 0, .62), 'under')
        for ax in (-1.1, 1.1):
            for y in (-.76, .76):
                tube(m, (x + ax, y - .07, .46), (x + ax, y + .07, .46), .46, 16, 'under')
    box(m, (L - 1.0, W - .4, .35), (0, 0, floor - .25), 'under')            # underframe
    if kind == 'tank':
        tube(m, (-hl + 1.2, 0, 2.6), (hl - 1.2, 0, 2.6), 1.45, 24, 'main')
        box(m, (L - .6, W - .3, .3), (0, 0, floor + .1), 'under')
        tube(m, (0, 0, 4.0), (0, 0, 4.4), .4, 12, 'trim')
        return m
    if kind == 'container':
        box(m, (L - .4, W, .35), (0, 0, floor + .1), 'under')
        for x in (-4.6, 4.6):
            box(m, (6.05, 2.44, 2.59), (x, 0, floor + .27 + 1.295), 'main')
        return m
    if kind == 'hopper':
        prof = [(-W / 2, H), (-W / 2, 2.4), (-.4, floor + .2), (.4, floor + .2), (W / 2, 2.4), (W / 2, H)]
        # open-top hopper: side walls + sloped bottom (outward faces), ends closed
        for k in range(len(prof) - 1):
            (y0, z0), (y1, z1) = prof[k], prof[k + 1]
            q = [(-hl + .5, y0, z0), (hl - .5, y0, z0), (hl - .5, y1, z1), (-hl + .5, y1, z1)]
            m.add(q, [(0, 1, 2, 3), (3, 2, 1, 0)], 'main')
        for x in (-hl + .5, hl - .5):
            m.add([(x, y, z) for y, z in prof], [tuple(range(len(prof))), tuple(range(len(prof) - 1, -1, -1))], 'main')
        return m
    # body shell (rounded roof) between the ends
    z0, z1 = floor, H - .35
    cab = .0
    prof = [(-W / 2, z0), (W / 2, z0), (W / 2, z1), (W / 2 - .35, H - .08), (W / 2 - .9, H), (-W / 2 + .9, H), (-W / 2 + .35, H - .08), (-W / 2, z1)]
    extrude_x(m, prof, -hl + cab, hl - cab, 'main')
    if band:
        for side in (1, -1):
            y = side * (W / 2 + .012)
            # one continuous glazing band with pillars every 2 m (trim)
            box(m, (L - 2.2, .02, band[1] - band[0]), (0, y, (band[0] + band[1]) / 2), 'window')
            for x in np.arange(-hl + 2.0, hl - 1.5, 2.0 if kind == 'passenger' else 6.0):
                box(m, (.18, .03, band[1] - band[0] + .02), (x, y, (band[0] + band[1]) / 2), 'main')
    for side in (1, -1):                                                     # doors
        y = side * (W / 2 + .02)
        n = doors
        for k in range(n):
            x = (-hl + L * (k + .5) / n) if n > 1 else 0.
            if kind == 'freight':
                box(m, (3.0, .05, H - floor - .5), (x, y, (floor + H - .5) / 2), 'trim')
            else:
                box(m, (1.3, .03, (band[1] if band else H - .6) - floor + .1), (x, y, (floor + (band[1] if band else H - .6)) / 2 + .05), 'trim')
    for e in range(cabs):                                                    # cab windscreens at the ends
        sx = 1 if e == 0 else -1
        x = sx * (hl + .012)
        if band:
            box(m, (.02, W - .6, (band[1] - band[0]) * 1.1), (x, 0, (band[0] + band[1]) / 2 + .1), 'window')
    if kind == 'passenger' or kind == 'loco':
        box(m, (L - 1.2, .03, .25), (0, W / 2 + .025, floor + .45), 'trim')     # livery stripe
        box(m, (L - 1.2, .03, .25), (0, -W / 2 - .025, floor + .45), 'trim')
    return m


for _n in CARS:
    KIT[_n] = (lambda n=_n: k_car(n))
    PRIMARY[_n] = 'main'
