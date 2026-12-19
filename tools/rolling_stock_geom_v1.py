"""MIT. Rolling stock v1 geometry: original procedural railway vehicles (no third-party models; CC0-equivalent).

Pure Python (numpy) so the catalogue can be checked offline; tools/rolling_stock_v1_blender.py writes one FBX per part and
tools/author_rolling_stock_v1.py imports them as Nanite meshes under /Game/RollingStockV1.

Frame: metres, ENU-local like the infrastructure kit: +X = forward (the "A"/cab end), +Y = left, +Z = up; car bodies have
their origin on the rail top at the car centre. Trucks / bogies have their origin on the rail top at the bogie centre;
wheelsets at the axle centre (z = wheel radius above the rail top); pantograph parts at their pivots.

Car bodies are built from a parametric cross-section (tumblehome, tilted side, superelliptic roof) swept along x
("side lines") and closed by end caps x = F(y, z) (a height field over the cross-section: rounded plan corners, windscreen
rake, long high-speed noses, flat gangway ends). Windows, doors, door seams and windscreens are cells of that structured
grid (grid lines placed on every feature edge), recessed by moving their vertices inward, so glazing frames and door
seams are real bevelled geometry with no coplanar overlays (no z-fighting under Nanite simplification).

Material slots (bound by tools/author_rolling_stock_v1.py to MI_RS_<Slot>, all children of M_RS_Master):
  body door roof under frame gap window lamp_head lamp_tail metal wheel sign grille freight container yellow tread load
Each face also carries a zone (UV2.y): 0 plain, 1 cab front (warning panel), 2 roof equipment, 3 side sill.
Every vertex exports UV1 = (local x, local z) and UV2 = (local y, zone) so liveries / grime are evaluated in the car
frame whatever the instance transform (moving trains never swim through world-space patterns).
"""
import math

import numpy as np

SLOTS = ('body', 'door', 'roof', 'under', 'frame', 'gap', 'window', 'lamp_head', 'lamp_tail', 'metal', 'wheel', 'sign', 'grille',
         'freight', 'container', 'yellow', 'tread', 'load')


class RSMesh:
    """Polygon soup with a material slot and zone per face (faces CCW seen from outside)."""

    def __init__(self):
        self.v = []; self.f = []; self.s = []; self.zn = []; self.zone = 0

    def add(self, verts, faces, slot, zone=None):
        base = len(self.v)
        self.v.extend([tuple(map(float, p)) for p in verts])
        z = self.zone if zone is None else zone
        for f in faces:
            self.f.append(tuple(base + i for i in f)); self.s.append(slot); self.zn.append(z)
        return base

    def bounds(self):
        v = np.asarray(self.v, float)
        return v.min(0), v.max(0)

    def triangles(self):
        return sum(len(f) - 2 for f in self.f)

    def transformed(self, R=None, t=(0, 0, 0)):
        out = RSMesh(); v = np.asarray(self.v, float)
        if R is not None:
            v = v @ np.asarray(R, float).T
        v = v + np.asarray(t, float)
        out.v = [tuple(p) for p in v]; out.f = list(self.f); out.s = list(self.s); out.zn = list(self.zn)
        return out

    def merge(self, other, R=None, t=(0, 0, 0)):
        o = other.transformed(R, t); base = len(self.v)
        self.v.extend(o.v); self.f.extend(tuple(base + i for i in f) for f in o.f); self.s.extend(o.s); self.zn.extend(o.zn)
        return self


# ------------------------------------------------------------------ primitives
def _frame(d, up=(0., 0., 1.)):
    d = np.asarray(d, float); d = d / (np.linalg.norm(d) or 1.)
    u = np.asarray(up, float)
    if abs(d @ u) > .98:
        u = np.array([1., 0., 0.]) if abs(d[0]) < .9 else np.array([0., 1., 0.])
    y = np.cross(u, d); y /= np.linalg.norm(y); z = np.cross(d, y)
    return d, y, z


def box(m, size, centre=(0, 0, 0), slot='body', axes=None, zone=None):
    sx, sy, sz = (np.asarray(size, float) / 2)
    c = np.asarray(centre, float)
    ax = np.eye(3) if axes is None else np.asarray(axes, float)
    pts = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz), (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]
    v = [c + p[0] * ax[0] + p[1] * ax[1] + p[2] * ax[2] for p in pts]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return m.add(v, f, slot, zone)


def rbox(m, size, centre=(0, 0, 0), r=.05, slot='body', seg=3, zone=None, ends=True):
    """Box with rounded edges along x (rounded-rectangle y/z profile extruded along x)."""
    sx, sy, sz = (np.asarray(size, float) / 2); cx, cy, cz = centre
    r = min(r, sy * .95, sz * .95)
    prof = []
    for (qy, qz, a0) in ((sy - r, -sz + r, -math.pi / 2), (sy - r, sz - r, 0.), (-sy + r, sz - r, math.pi / 2), (-sy + r, -sz + r, math.pi)):
        for k in range(seg + 1):
            a = a0 + (math.pi / 2) * k / seg
            prof.append((cy + qy + r * math.cos(a), cz + qz + r * math.sin(a)))
    extrude_x(m, prof, cx - sx, cx + sx, slot, caps=ends, zone=zone)


def member(m, p, q, w, h=None, slot='metal', up=(0, 0, 1), zone=None):
    p = np.asarray(p, float); q = np.asarray(q, float); L = np.linalg.norm(q - p)
    d, y, z = _frame(q - p, up)
    return box(m, (L, w, h if h is not None else w), (p + q) / 2, slot, (d, y, z), zone)


def ring2(r, seg, a0=0.):
    return [(r * math.cos(a0 + 2 * math.pi * k / seg), r * math.sin(a0 + 2 * math.pi * k / seg)) for k in range(seg)]


def tube(m, p, q, r, seg=12, slot='metal', r2=None, caps=True, zone=None, up=(0, 0, 1)):
    p = np.asarray(p, float); q = np.asarray(q, float)
    d, y, z = _frame(q - p, up)
    r2 = r if r2 is None else r2
    v = [p + a * y + b * z for a, b in ring2(r, seg)] + [q + a * y * (r2 / r) + b * z * (r2 / r) for a, b in ring2(r, seg)]
    f = [(k, (k + 1) % seg, seg + (k + 1) % seg, seg + k) for k in range(seg)]
    if caps:
        f += [tuple(range(seg - 1, -1, -1)), tuple(range(seg, 2 * seg))]
    return m.add(v, f, slot, zone)


def polytube(m, pts, r, seg=8, slot='metal', zone=None):
    for a, b in zip(pts[:-1], pts[1:]):
        tube(m, a, b, r, seg, slot, zone=zone)


def sphere(m, r, centre=(0, 0, 0), seg=16, rings=8, slot='metal', flat=(1., 1., 1.), zone=None):
    c = np.asarray(centre, float); fl = np.asarray(flat, float)
    v = [c + np.array((0, 0, r)) * fl]
    for i in range(1, rings):
        phi = math.pi * i / rings
        for a, b in ring2(r * math.sin(phi), seg):
            v.append(c + np.array((a, b, r * math.cos(phi))) * fl)
    v.append(c + np.array((0, 0, -r)) * fl)
    f = [(0, 1 + k, 1 + (k + 1) % seg) for k in range(seg)]
    for i in range(rings - 2):
        b0, b1 = 1 + i * seg, 1 + (i + 1) * seg
        f += [(b0 + k, b1 + k, b1 + (k + 1) % seg, b0 + (k + 1) % seg) for k in range(seg)]
    last = len(v) - 1; b0 = 1 + (rings - 2) * seg
    f += [(b0 + k, last, b0 + (k + 1) % seg) for k in range(seg)]
    return m.add(v, f, slot, zone)


def extrude_x(m, profile, x0, x1, slot='body', caps=True, zone=None):
    """Prism of a CCW (seen from +x) y/z profile between x0 and x1."""
    n = len(profile)
    v = [(x0, y, z) for y, z in profile] + [(x1, y, z) for y, z in profile]
    f = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
    if caps:
        f += [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    return m.add(v, f, slot, zone)


def extrude_y(m, profile, y0, y1, slot='body', caps=True, zone=None):
    """Prism of an x/z profile (CCW seen from +y) between y0 and y1."""
    n = len(profile)
    v = [(x, y1, z) for x, z in profile] + [(x, y0, z) for x, z in profile]
    f = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
    if caps:
        f += [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    return m.add(v, f, slot, zone)


def disc_y(m, centre, r, w, seg=24, slot='metal', r_in=None, zone=None):
    """Cylinder along y centred at centre (width w); r_in: ring (hole) when given."""
    cx, cy, cz = centre
    if r_in is None:
        return tube(m, (cx, cy - w / 2, cz), (cx, cy + w / 2, cz), r, seg, slot, zone=zone, up=(1, 0, 0))
    pts_o = [(cx + r * math.cos(2 * math.pi * k / seg), cz + r * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
    pts_i = [(cx + r_in * math.cos(2 * math.pi * k / seg), cz + r_in * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
    v = [(x, cy + w / 2, z) for x, z in pts_o] + [(x, cy - w / 2, z) for x, z in pts_o] + \
        [(x, cy + w / 2, z) for x, z in pts_i] + [(x, cy - w / 2, z) for x, z in pts_i]
    n = seg; f = []
    for k in range(n):
        k1 = (k + 1) % n
        f.append((k, k1, n + k1, n + k))                 # outer
        f.append((2 * n + k1, 2 * n + k, 3 * n + k, 3 * n + k1))   # inner
        f.append((k1, k, 2 * n + k, 2 * n + k1))         # +y face
        f.append((n + k, n + k1, 3 * n + k1, 3 * n + k))   # -y face
    return m.add(v, f, slot, zone)


def lathe_y(m, prof, centre=(0, 0, 0), seg=32, slot='wheel', zone=None, slots=None):
    """Surface of revolution about the y axis through centre: prof = [(radius, y)] ordered so the outside is on the left;
    slots: optional slot per profile segment."""
    cx, cy, cz = centre; n = len(prof)
    v = []
    for k in range(seg):
        a = 2 * math.pi * k / seg; ca, sa = math.cos(a), math.sin(a)
        for r, y in prof:
            v.append((cx + r * ca, cy + y, cz + r * sa))
    base = len(m.v); m.v.extend(tuple(map(float, p)) for p in v)
    for k in range(seg):
        k1 = (k + 1) % seg
        for i in range(n - 1):
            m.f.append(tuple(base + q for q in (k * n + i, k * n + i + 1, k1 * n + i + 1, k1 * n + i)))
            m.s.append(slots[i] if slots else slot); m.zn.append(m.zone if zone is None else zone)
    return base


def fix_winding(m, centre=None):
    """Flip faces whose normal points toward the given interior point (for closed convex-ish pieces)."""
    v = np.asarray(m.v, float)
    c = v.mean(0) if centre is None else np.asarray(centre, float)
    for k, f in enumerate(m.f):
        p = v[list(f)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-12 and len(f) > 3:
            n = np.cross(p[2] - p[0], p[3] - p[0])
        if n @ (p.mean(0) - c) < 0:
            m.f[k] = tuple(reversed(f))


# ------------------------------------------------------------------ car body (swept section + end caps)
class Section:
    """Car body cross-section: underside zb, waist (max width) zwaist, cantrail zcant, roof top H (superellipse)."""

    def __init__(self, W, H, zb, zwaist, zcant, tumble=.08, tilt=2.0, roof_n=2.6, nroof=12):
        self.W, self.H, self.zb, self.zw, self.zc = W, H, zb, zwaist, zcant
        self.tumble, self.tilt, self.n, self.nroof = tumble, tilt, roof_n, nroof

    def hw(self, z):
        if z <= self.zw:
            u = (self.zw - z) / max(self.zw - self.zb, 1e-6)
            return self.W / 2 - self.tumble * u * u
        return self.W / 2 - (min(z, self.zc) - self.zw) * math.tan(math.radians(self.tilt))

    def roof(self, zextra=()):
        yc = self.hw(self.zc); out = []
        phis = [(math.pi / 2) * k / self.nroof for k in range(1, self.nroof + 1)]
        for z in zextra:
            if self.zc < z < self.H - 1e-3:
                phis.append(math.asin(min(1., ((z - self.zc) / (self.H - self.zc)) ** (self.n / 2))))
        phis = sorted(set(round(p, 6) for p in phis))
        for k, phi in enumerate(phis, 1):
            k = self.nroof if phi >= math.pi / 2 - 1e-9 else 0
            c, s = math.cos(phi), math.sin(phi)
            y = yc * (abs(c) ** (2 / self.n)) if k < self.nroof else 0.
            z = self.zc + (self.H - self.zc) * (abs(s) ** (2 / self.n))
            out.append((y, z))
        return out


class EndSpec:
    """End cap x = tip - F(v, z): v = |y| / half-width of that row. kind: 'cab' (nose) or 'flat' (gangway / end wall)."""

    def __init__(self, kind='flat', Lp=0., ep=2., corner=.12, rake=0., z_rake=2.0, Lz=0., ez=1.6, z_nose=1.0, top_r=.15,
                 chin=0., z_chin=.8, K=None, ws=None, lamps=(), sign=None, warning=True):
        self.kind = kind; self.Lp = Lp; self.ep = ep; self.corner = corner; self.rake = rake; self.z_rake = z_rake
        self.Lz = Lz; self.ez = ez; self.z_nose = z_nose; self.top_r = top_r; self.chin = chin; self.z_chin = z_chin
        self.K = K or (3 if kind == 'flat' else 12); self.ws = ws; self.lamps = lamps; self.sign = sign; self.warning = warning

    def depth(self, v, z, sec, hw_row):
        """Recession from the tip (>= 0) at normalised lateral v in [0, 1] and height z."""
        d = self.Lp * (v ** self.ep)
        rc = min(self.corner, hw_row * .9)
        if rc > 1e-4:
            u = (v * hw_row - (hw_row - rc)) / rc
            if u > 0:
                d += rc * (1 - math.sqrt(max(0., 1 - min(u, 1.) ** 2)))
        if self.rake > 0 and z > self.z_rake:
            t = z - self.z_rake
            d += t * math.tan(math.radians(self.rake)) * min(1., t / .35) ** .5
        if self.Lz > 0 and z > self.z_nose:
            d += self.Lz * ((z - self.z_nose) / max(sec.H - self.z_nose, 1e-3)) ** self.ez
        if self.Lz > 0 and z < self.z_nose:
            d += .35 * self.Lz * ((self.z_nose - z) / max(self.z_nose - sec.zb, 1e-3)) ** 2.2 * .25
        rt = self.top_r
        if rt > 1e-4 and z > sec.H - rt:
            u = (z - (sec.H - rt)) / rt
            d += rt * (1 - math.sqrt(max(0., 1 - min(u, 1.) ** 2)))
        if self.chin > 0 and z < self.z_chin:
            d += (self.z_chin - z) * math.tan(math.radians(self.chin))
        return d


def body(m, L, sec, front, rear, feats=(), x_extra=(), z_extra=(), y_extra=(), roof_slot='roof'):
    """Closed car body shell between x = -L/2 and +L/2.

    feats: rectangles on both sides of the mid zone, in priority order: dict(x0, x1, z0, z1, slot, inset, side (0 both,
    +1 left, -1 right), zone). Their edges become grid lines. The front / rear EndSpec's windscreen (ws = dict(y, z0, z1,
    frame, inset)) and lamps are cells of the end cap grid. Returns a dict with the surface evaluators.
    """
    hl = L / 2
    zlev = set(np.round(np.arange(sec.zb + .15, sec.zc, .18), 4).tolist())
    xs = set()
    for f in feats:
        for z in (f['z0'], f['z1']):
            if sec.zb < z < sec.zc:
                zlev.add(round(z, 4))
        xs.update((round(f['x0'], 4), round(f['x1'], 4)))
    for e in (front, rear):
        if e.ws:
            for z in (e.ws['z0'] - e.ws['frame'], e.ws['z0'], e.ws['z1'], e.ws['z1'] + e.ws['frame']):
                if sec.zb < z < sec.H:
                    zlev.add(round(z, 4))
        for lp in e.lamps:
            for z in (lp['z0'], lp['z1']):
                if sec.zb < z < sec.H:
                    zlev.add(round(z, 4))
        if e.sign:
            for z in (e.sign['z0'], e.sign['z1']):
                if sec.zb < z < sec.H:
                    zlev.add(round(z, 4))
    zlev.update(round(z, 4) for z in z_extra if sec.zb < z < sec.zc)
    zl = sorted(z for z in zlev if sec.zb + 1e-3 < z < sec.zc - 1e-3)
    zroof = [z for z in zlev if z > sec.zc + 1e-3]
    # lateral columns for caps + bottom (positive half; mirrored)
    ycols = set()
    for e in (front, rear):
        if e.ws:
            ycols.update((round(e.ws['y'], 4), round(e.ws['y'] + e.ws['frame'], 4)))
        for lp in e.lamps:
            ycols.update((round(abs(lp['y0']), 4), round(abs(lp['y1']), 4)))
        if e.sign:
            ycols.update((round(abs(e.sign['y']), 4),))
    ycols.update(round(abs(y), 4) for y in y_extra)
    ycols = sorted(ycols)
    VF = list(np.linspace(0, .8, 15)) + [.85, .89, .925, .95, .97, .985, .995]

    def row_cols(h):
        c = sorted(set([round(v * h, 4) for v in VF[1:]] + [y for y in ycols if 1e-3 < y < h - .012]))
        return [y for i, y in enumerate(c) if y < h - .006 and (i == 0 or y - c[i - 1] > .004)]
    hb = sec.hw(sec.zb)
    right = [(0., sec.zb, 'b')] + [(y, sec.zb, 'b') for y in row_cols(hb)] + [(hb, sec.zb, 'b')]
    right += [(sec.hw(z), z, 's') for z in zl] + [(sec.hw(sec.zc), sec.zc, 's')]
    right += [(y, z, 'r') for y, z in sec.roof(zroof)]
    nR = len(right)
    ring = right + [(-y, z, r) for (y, z, r) in reversed(right[1:-1])]
    nr = len(ring)
    P2 = np.array([(y, z) for y, z, _ in ring])
    # outward 2D normals of the ring (CCW seen from +x: y right, z up -> outward = rotate tangent by -90 deg)
    tg = np.roll(P2, -1, 0) - np.roll(P2, 1, 0)
    N2 = np.column_stack([tg[:, 1], -tg[:, 0]]); N2 /= np.maximum(np.linalg.norm(N2, axis=1, keepdims=True), 1e-9)

    def row_hw(j):
        return abs(ring[j][0])

    def cap_x(e, y, z, hw_row, sign):
        v = min(abs(y) / max(hw_row, 1e-6), 1.)
        return sign * (hl - e.depth(v, z, sec, hw_row))

    # per ring point: line end x (front / rear)
    fend = np.array([cap_x(front, y, z, abs(y) if r != 'b' else hb, 1) if r != 'b' else cap_x(front, y, z, hb, 1) for y, z, r in ring])
    rend = np.array([cap_x(rear, y, z, abs(y) if r != 'b' else hb, -1) if r != 'b' else cap_x(rear, y, z, hb, -1) for y, z, r in ring])
    xf0 = float(fend.min()) - .02; xr0 = float(rend.max()) + .02
    mid = sorted(set([round(x, 4) for x in np.arange(xr0, xf0, .8)] + [xr0, xf0] + [x for x in xs if xr0 < x < xf0] +
                     [round(x, 4) for x in x_extra if xr0 < x < xf0]))
    mid = [x for i, x in enumerate(mid) if i == 0 or x - mid[i - 1] > 1e-3]
    Kf, Kr = front.K, rear.K
    # vertices: lines[r][i]
    vid = np.zeros((nr, Kr + len(mid) + Kf), int)
    insetv = np.zeros((nr, len(mid)))

    def inset_at(x, y, z):
        d = 0.
        sd = 1 if y > 0 else -1
        for f in feats:
            if f.get('inset', 0) <= 0 or (f.get('side', 0) and f['side'] != sd):
                continue
            if f['x0'] - 1e-4 <= x <= f['x1'] + 1e-4 and f['z0'] - 1e-4 <= z <= f['z1'] + 1e-4:
                d = max(d, f['inset'])
        return d

    base = len(m.v)
    allv = []
    for r, (y, z, reg) in enumerate(ring):
        xl = [rend[r] + (xr0 - rend[r]) * (k / Kr) for k in range(Kr)] + list(mid) + [xf0 + (fend[r] - xf0) * ((k + 1) / Kf) for k in range(Kf)]
        for i, x in enumerate(xl):
            yy, zz = y, z
            if Kr <= i < Kr + len(mid) and reg == 's':
                d = inset_at(x, y, z)
                if d > 0:
                    yy -= N2[r, 0] * d; zz -= N2[r, 1] * d
            vid[r, i] = base + len(allv); allv.append((x, yy, zz))
    m.v.extend(allv)
    ni = vid.shape[1]

    def feat_slot(x, y, z):
        sd = 1 if y > 0 else -1
        for f in feats:
            if f.get('side', 0) and f['side'] != sd:
                continue
            if f['x0'] <= x <= f['x1'] and f['z0'] <= z <= f['z1']:
                return f['slot'], f.get('zone', 0)
        return 'body', 0

    for r in range(nr):
        r1 = (r + 1) % nr
        (ya, za, ra), (yb, zb_, rb) = ring[r], ring[r1]
        for i in range(ni - 1):
            q = (vid[r, i], vid[r1, i], vid[r1, i + 1], vid[r, i + 1])
            zc_ = (za + zb_) / 2
            if ra == 'b' and rb == 'b':
                slot, zone = 'under', 0
            elif ra == 'r' or rb == 'r' or zc_ > sec.zc + 1e-3:
                slot, zone = roof_slot, 0
            elif Kr <= i and i + 1 < Kr + len(mid):
                xc = (mid[i - Kr] + mid[i + 1 - Kr]) / 2
                slot, zone = feat_slot(xc, (ya + yb) / 2, zc_)
            else:
                slot, zone = 'body', 0
            m.f.append(q); m.s.append(slot); m.zn.append(zone)

    # end caps
    def cap(e, sign, col):
        rows = [[k for k in range(nr) if ring[k][2] == 'b']]
        rows[0].sort(key=lambda k: ring[k][0])
        for j in range(nR):
            if ring[j][2] in ('s', 'r') and j < nR - 1:
                jm = nR + (nR - 2 - j)
                rows.append([jm, j])
        rows.append([nR - 1])
        rv = []                                            # rows of (vertex index, y, z)
        for ri, row in enumerate(rows):
            if ri == 0:
                rv.append([(vid[k, col], ring[k][0], ring[k][1]) for k in row]); continue
            if len(row) == 1:
                rv.append([(vid[row[0], col], 0., ring[row[0]][1])]); continue
            jm, j = row; y0, z = ring[j][0], ring[j][1]
            inner = row_cols(y0)
            ylist = [-y for y in reversed(inner)] + [0.] + inner
            pts = [(vid[jm, col], -y0, z)]
            for y in ylist:
                x = cap_x(e, y, z, y0, sign); d = 0.
                if e.ws and abs(y) <= e.ws['y'] + 1e-4 and e.ws['z0'] - 1e-4 <= z <= e.ws['z1'] + 1e-4:
                    d = e.ws['inset']
                for lp in e.lamps:
                    if lp['y0'] - 1e-4 <= abs(y) <= lp['y1'] + 1e-4 and lp['z0'] - 1e-4 <= z <= lp['z1'] + 1e-4:
                        d = max(d, lp.get('inset', .015))
                if e.sign and abs(y) <= e.sign['y'] + 1e-4 and e.sign['z0'] - 1e-4 <= z <= e.sign['z1'] + 1e-4:
                    d = max(d, .012)
                if d:
                    # recess along the local surface normal (finite differences of the cap height field)
                    h = .01
                    dxdy = (cap_x(e, y + h, z, y0, sign) - cap_x(e, y - h, z, y0, sign)) / (2 * h)
                    dxdz = (cap_x(e, y, z + h, y0, sign) - cap_x(e, y, z - h, y0, sign)) / (2 * h)
                    n = np.array([1., -dxdy * sign, -dxdz * sign]) * sign
                    n /= np.linalg.norm(n)
                    px, py, pz = np.array([x, y, z]) - n * d
                else:
                    px, py, pz = x, y, z
                pts.append((len(m.v), y, z)); m.v.append((px, py, pz))
            pts.append((vid[j, col], y0, z))
            rv.append(pts)
        for a, b in zip(rv[:-1], rv[1:]):
            i = j = 0
            while i < len(a) - 1 or j < len(b) - 1:
                if j == len(b) - 1 or (i < len(a) - 1 and a[i + 1][1] <= b[j + 1][1]):
                    tri = (a[i], a[i + 1], b[j]); i += 1
                else:
                    tri = (a[i], b[j + 1], b[j]); j += 1
                yc = sum(t[1] for t in tri) / 3; zc_ = sum(t[2] for t in tri) / 3
                slot, zone = 'body', 1
                if e.ws and abs(yc) <= e.ws['y'] and e.ws['z0'] <= zc_ <= e.ws['z1']:
                    slot = 'window'
                elif e.ws and abs(yc) <= e.ws['y'] + e.ws['frame'] and e.ws['z0'] - e.ws['frame'] <= zc_ <= e.ws['z1'] + e.ws['frame']:
                    slot = 'frame'
                for lp in e.lamps:
                    if lp['y0'] <= abs(yc) <= lp['y1'] and lp['z0'] <= zc_ <= lp['z1']:
                        slot = lp['slot']
                if e.sign and abs(yc) <= e.sign['y'] and e.sign['z0'] <= zc_ <= e.sign['z1'] and slot == 'body':
                    slot = 'sign'
                if slot == 'body' and zc_ > sec.zc + .02 and e.kind == 'flat':
                    slot = roof_slot
                if slot == 'body' and zc_ <= sec.zb + 1e-3:
                    slot = 'under'
                if e.kind == 'flat' or not e.warning:
                    zone = 0
                # winding: outward for the front (+x) cap; flipped for the rear
                f = (tri[0][0], tri[1][0], tri[2][0]) if sign > 0 else (tri[0][0], tri[2][0], tri[1][0])
                m.f.append(f); m.s.append(slot); m.zn.append(zone)

    cap(front, 1, ni - 1)
    cap(rear, -1, 0)
    return dict(xf0=xf0, xr0=xr0, hl=hl, sec=sec, cap_x=lambda e, y, z, sign: cap_x(e, y, z, sec.hw(z), sign))


def orient_check(m, first_face, centre):
    """Make faces [first_face:] face away from the given interior point on average (shell built CCW; sanity flip)."""
    v = np.asarray(m.v, float); s = 0.
    for f in m.f[first_face:]:
        p = v[list(f)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        s += n @ (p.mean(0) - np.asarray(centre))
    if s < 0:
        for k in range(first_face, len(m.f)):
            m.f[k] = tuple(reversed(m.f[k]))
    return s


def shell(m, *a, **kw):
    f0 = len(m.f)
    info = body(m, *a, **kw)
    sec = a[1]
    orient_check(m, f0, (0, 0, (sec.zb + sec.H) / 2))
    return info


# ------------------------------------------------------------------ side features
def windows_row(x0, x1, z0, z1, w, pitch, frame=.035, inset=.022, side=0, skip=()):
    """Evenly spaced windows (width w) in [x0, x1]; returns window + frame feature dicts (window first)."""
    n = max(1, int((x1 - x0 + pitch - w) // pitch))
    span = (n - 1) * pitch + w; s0 = (x0 + x1) / 2 - span / 2
    win, frm = [], []
    for k in range(n):
        a = s0 + k * pitch; b = a + w
        if any(a < sb and b > sa for sa, sb in skip):
            continue
        win.append(dict(x0=a, x1=b, z0=z0, z1=z1, slot='window', inset=inset, side=side))
        frm.append(dict(x0=a - frame, x1=b + frame, z0=z0 - frame, z1=z1 + frame, slot='frame', inset=0., side=side))
    return win, frm


def door(xc, w, z0, z1, leaves=2, gap=.022, inset=.014, win=None, margin=.14, frame=.03, side=0, slot='door'):
    """Door features (priority order): door windows, their frames, leaf gap, leaf, outer seam."""
    x0, x1 = xc - w / 2, xc + w / 2
    hi, lo = [], []
    if win:
        lw = w / leaves
        for k in range(leaves):
            a = x0 + k * lw + margin * (1 if (k == 0 or leaves == 1) else .55)
            b = x0 + (k + 1) * lw - margin * (1 if (k == leaves - 1 or leaves == 1) else .55)
            hi.append(dict(x0=a, x1=b, z0=win[0], z1=win[1], slot='window', inset=inset + .016, side=side))
            lo.append(dict(x0=a - frame, x1=b + frame, z0=win[0] - frame, z1=win[1] + frame, slot='frame', inset=inset, side=side))
    gaps = []
    if leaves == 2:
        gaps.append(dict(x0=xc - gap / 2, x1=xc + gap / 2, z0=z0, z1=z1, slot='gap', inset=inset + .01, side=side))
    leaf = [dict(x0=x0, x1=x1, z0=z0, z1=z1, slot=slot, inset=inset, side=side)]
    seam = [dict(x0=x0 - gap, x1=x1 + gap, z0=z0 - .005, z1=z1 + gap, slot='gap', inset=0., side=side)]
    return hi + lo + gaps + leaf + seam


# ------------------------------------------------------------------ shared details
def gangway(m, x_end, sgn, w=2.0, z0=1.15, z1=3.25, depth=.42, folds=6):
    """Rubber bellows at a car end (x_end = body end, sgn = +1 front / -1 rear), half the coupled gap."""
    for k in range(folds):
        x = x_end + sgn * (depth * (k + .5) / folds)
        e = .03 if k % 2 == 0 else 0.
        rbox(m, (depth / folds * .8, w + e, z1 - z0 + e), (x, 0, (z0 + z1) / 2), .12, 'frame', 2)
    box(m, (.04, w + .1, z1 - z0 + .1), (x_end + sgn * depth, 0, (z0 + z1) / 2), 'frame')


def scharfenberg(m, x_end, sgn, z=1.03, length=.75):
    a = np.array([x_end - sgn * .3, 0, z]); b = np.array([x_end + sgn * length, 0, z])
    tube(m, a, b, .08, 10, 'metal')
    box(m, (.2, .36, .34), (x_end + sgn * (length + .05), 0, z), 'metal')
    box(m, (.05, .28, .16), (x_end + sgn * (length + .17), 0, z + .02), 'gap')
    tube(m, (x_end + sgn * (length - .1), -.14, z - .2), (x_end + sgn * (length - .1), .14, z - .2), .03, 6, 'metal', up=(1, 0, 0))


def knuckle(m, x_end, sgn, z=.88, length=.55):
    """AAR knuckle coupler with draft-gear housing and cut lever."""
    tube(m, (x_end - sgn * .4, 0, z), (x_end + sgn * length, 0, z), .085, 10, 'metal')
    box(m, (.26, .3, .3), (x_end + sgn * (length + .08), 0, z), 'metal')
    box(m, (.2, .1, .26), (x_end + sgn * (length + .2), .1, z), 'metal')
    polytube(m, [(x_end + sgn * .1, -1.25, z + .25), (x_end + sgn * .1, -.2, z + .25), (x_end + sgn * .45, -.05, z + .1)], .016, 6, 'metal')


def buffers(m, x_end, sgn, z=1.06, spread=1.75):
    for y in (-spread / 2, spread / 2):
        tube(m, (x_end - sgn * .05, y, z), (x_end + sgn * .38, y, z), .11, 14, 'metal')
        tube(m, (x_end + sgn * .38, y, z), (x_end + sgn * .62, y, z), .085, 14, 'metal')
        tube(m, (x_end + sgn * .62, y, z), (x_end + sgn * .66, y, z), .2, 20, 'metal')
    box(m, (.25, .3, .25), (x_end + sgn * .3, 0, z), 'metal')
    polytube(m, [(x_end + sgn * .3, 0, z), (x_end + sgn * .6, 0, z - .12), (x_end + sgn * .7, 0, z - .05)], .025, 6, 'metal')


def underframe_boxes(m, x0, x1, zb, W, seed=1, skirt=False, zfloor=None):
    """Equipment cases between the bogies (converters, compressors, tanks, batteries)."""
    rng = np.random.default_rng(seed); x = x0
    while x < x1 - .6:
        L = float(rng.uniform(.9, 2.6)); L = min(L, x1 - x)
        h = float(rng.uniform(.35, .62)); w = float(rng.uniform(1.6, W - .5))
        kind = rng.random()
        if kind < .15:
            tube(m, (x + .1, -w / 4, zb - .25), (x + L - .1, -w / 4, zb - .25), .22, 14, 'under', up=(0, 0, 1))
            tube(m, (x + .1, w / 4, zb - .25), (x + L - .1, w / 4, zb - .25), .22, 14, 'under', up=(0, 0, 1))
        else:
            rbox(m, (L - .08, w, h), (x + L / 2, 0, zb - h / 2), .04, 'under', 2)
            if kind > .7:   # louvred cover
                for k in range(int(L / .12)):
                    box(m, (.03, .02, h * .6), (x + .1 + k * .12, w / 2 + .01, zb - h / 2), 'grille')
        x += L + float(rng.uniform(.1, .5))
    if skirt:
        box(m, (x1 - x0, W - .06, .05), ((x0 + x1) / 2, 0, zb - .3), 'under')


def roof_ac(m, x, W, H, L=3.2, h=.42, slot='roof'):
    rbox(m, (L, W * .62, h), (x, 0, H - .05 + h / 2), .12, slot, 3, zone=2)
    for k in range(-1, 2):
        tube(m, (x + k * .9, 0, H + h - .06), (x + k * .9, 0, H + h - .02), .28, 18, 'grille', zone=2)
    for y in (-W * .31, W * .31):
        for k in range(int(L / .1) - 2):
            box(m, (.025, .015, h * .5), (x - L / 2 + .15 + k * .1, y + (.01 if y > 0 else -.01), H + h / 2 - .02), 'grille', zone=2)


def handrail_v(m, x, y, z0, z1, slot='metal'):
    polytube(m, [(x, y, z0), (x, y + (.06 if y > 0 else -.06), z0 + .05), (x, y + (.06 if y > 0 else -.06), z1 - .05), (x, y, z1)], .016, 6, slot)


def wiper(m, p, length=.9, ang=70.):
    a = math.radians(ang)
    q = np.asarray(p, float) + np.array([0, -length * math.cos(a), length * math.sin(a)])
    member(m, p, q, .02, .015, 'gap')


# ------------------------------------------------------------------ running gear
def wheel_profile(r, flange=.028, width=.135):
    """(radius, y) outer contour of one wheel (tread + flange + web + hub), y from the back (flange) face outward."""
    return [(.09, 0.), (.16, .0), (r - .07, .02), (r + flange * .6, .0), (r + flange, .012), (r + flange * .5, .03), (r, .045),
            (r - .006, width), (r - .05, width + .002), (r - .09, .09), (.2, .08), (.17, .14), (.09, .14), (.09, 0.)]


def k_wheelset(r=.46, gauge=1.435, discs=0, holes=True):
    """Wheelset: axle + two flanged wheels (origin at the axle centre); discs: axle-mounted brake discs."""
    m = RSMesh(); g2 = gauge / 2 + .035
    tube(m, (0, -g2 - .25, 0), (0, g2 + .25, 0), .085, 14, 'wheel', up=(1, 0, 0))
    for sd in (1, -1):
        prof = [(r_, sd * (g2 - .045 + y)) for r_, y in wheel_profile(r)]
        sl = ['wheel', 'wheel', 'wheel', 'tread', 'tread', 'tread', 'tread', 'tread', 'wheel', 'wheel', 'wheel', 'wheel', 'wheel']
        if sd < 0:
            prof = prof[::-1]; sl = sl[::-1]
        lathe_y(m, prof, (0, 0, 0), 48, 'wheel', slots=sl)
        if holes:                                   # web holes / balance marks: make the rotation readable
            for k in range(6):
                a = 2 * math.pi * k / 6 + .3
                cx, cz = (r * .62) * math.cos(a), (r * .62) * math.sin(a)
                tube(m, (cx, sd * (g2 + .04), cz), (cx, sd * (g2 + .052), cz), .035, 8, 'gap', up=(1, 0, 0))
            # paint slip mark across the rim (white)
            box(m, (.035, .02, .07), (0, sd * (g2 + .1), r - .03), 'yellow')
    for k in range(discs):
        y = (-1 + 2 * (k + .5) / discs) * .35
        disc_y(m, (0, y, 0), r * .72, .11, 28, 'metal', r_in=.12)
    return m


def axlebox(m, x, y, z, slot='under'):
    tube(m, (x, y - .12, z), (x, y + .12, z), .14, 14, slot, up=(1, 0, 0))
    tube(m, (x, y + (.12 if y > 0 else -.12), z), (x, y + (.16 if y > 0 else -.16), z), .1, 12, slot, up=(1, 0, 0))


def coil(m, c, r=.11, h=.3, turns=5, wire=.022, seg=10):
    pts = []
    for k in range(turns * seg + 1):
        a = 2 * math.pi * k / seg
        pts.append((c[0] + r * math.cos(a), c[1] + r * math.sin(a), c[2] + h * k / (turns * seg)))
    polytube(m, pts, wire, 6, 'metal')


def k_bogie_pass(wb=2.5, r=.46, gauge=1.435, motor=False, yaw_dampers=False, low=False):
    """Passenger bogie frame (H-frame, primary coils, air springs, dampers, disc brake calipers); wheelsets separate."""
    m = RSMesh(); g2 = gauge / 2 + .035; ys = g2 + .12; zr = r
    zf = r + .18 if not low else r + .1
    for sd in (1, -1):
        y = sd * ys
        # side frame: fish-bellied beam with dips over the axleboxes
        pts = [(-wb / 2 - .55, zf + .02), (-wb / 2, zf + .12), (-.7, zf - .02), (.7, zf - .02), (wb / 2, zf + .12), (wb / 2 + .55, zf + .02)]
        for (xa, za), (xb, zb) in zip(pts[:-1], pts[1:]):
            member(m, (xa, y, za), (xb, y, zb), .16, .2, 'under', up=(0, 0, 1))
        for ax in (-wb / 2, wb / 2):
            axlebox(m, ax, y, zr)
            coil(m, (ax + .25, y, zr + .02), .08, .2, 4)
            coil(m, (ax - .25, y, zr + .02), .08, .2, 4)
            tube(m, (ax, y + sd * .17, zr + .18), (ax + .55, y + sd * .14, zr + .45), .025, 8, 'yellow')   # primary damper
        tube(m, (0, y, zf + .1), (0, y, zf + .42), .26, 20, 'gap')            # air spring bellows
        tube(m, (0, y, zf + .42), (0, y, zf + .47), .29, 20, 'under')
        member(m, (-.5, y + sd * .14, zf - .05), (.6, y + sd * .14, zf + .28), .04, .04, 'yellow')   # secondary damper
        if yaw_dampers:
            member(m, (-.2, y + sd * .25, zf + .15), (-1.2, y + sd * .3, zf + .2), .06, .06, 'metal')
        for ax in (-wb / 2, wb / 2):                  # tread brake / caliper units
            box(m, (.18, .14, .22), (ax + (.62 if ax > 0 else -.62) * .7, y - sd * .1, zr + .05), 'under')
    for x in (-.38, .38):                               # transoms
        member(m, (x, -ys, zf - .02), (x, ys, zf - .02), .2, .18, 'under', up=(0, 0, 1))
    if motor:
        for ax in (-wb / 2, wb / 2):
            rbox(m, (.55, .9, .5), (ax * .55, -.2, zr + .02), .1, 'under', 2)
            box(m, (.4, .3, .35), (ax * .78, .3, zr), 'under')
    return m


def k_truck_freight(wb=1.73, r=.457, gauge=1.435):
    """Three-piece freight truck: cast side frames (arched with spring window), bolster, spring nests, adapters."""
    m = RSMesh(); g2 = gauge / 2 + .035; y0 = g2 + .1; zr = r
    for sd in (1, -1):
        y = sd * y0
        top = [(-wb / 2 - .32, zr + .05), (-wb / 2 + .05, zr + .2), (-.42, zr + .32), (.42, zr + .32), (wb / 2 - .05, zr + .2), (wb / 2 + .32, zr + .05)]
        bot = [(-wb / 2 - .32, zr - .06), (-wb / 2 + .2, zr - .1), (-.5, zr - .32), (.5, zr - .32), (wb / 2 - .2, zr - .1), (wb / 2 + .32, zr - .06)]
        for (xa, za), (xb, zb) in zip(top[:-1], top[1:]):
            member(m, (xa, y, za), (xb, y, zb), .1, .11, 'under')
        for (xa, za), (xb, zb) in zip(bot[:-1], bot[1:]):
            member(m, (xa, y, za), (xb, y, zb), .1, .1, 'under')
        for x in (-.45, .45):                              # spring window columns
            member(m, (x, y, zr - .3), (x, y, zr + .3), .1, .08, 'under')
        for k in range(3):                                 # spring nest
            coil(m, (-.24 + k * .24, y, zr - .3), .085, .26, 4, .025)
        for ax in (-wb / 2, wb / 2):
            box(m, (.32, .2, .2), (ax, y, zr + .02), 'under')       # roller bearing adapter
            tube(m, (ax, y + sd * .1, zr), (ax, y + sd * .17, zr), .1, 12, 'metal', up=(1, 0, 0))
    member(m, (0, -y0 - .05, zr + .02), (0, y0 + .05, zr + .02), .36, .3, 'under')       # bolster
    box(m, (.7, .7, .08), (0, 0, zr + .2), 'under')
    for sd in (1, -1):
        box(m, (.18, .3, .14), (0, sd * .65, zr + .24), 'under')        # side bearings
    return m


def k_truck_loco(axles=3, wb=2.0, r=.53, gauge=1.435):
    """Locomotive truck (B or C): fabricated side frames, axlebox coils, traction motors, sand boxes, brake cylinders."""
    m = RSMesh(); g2 = gauge / 2 + .035; y0 = g2 + .14; zr = r
    xs = [(k - (axles - 1) / 2) * wb for k in range(axles)]
    Lf = (axles - 1) * wb + 1.6
    for sd in (1, -1):
        y = sd * y0
        rbox(m, (Lf, .14, .34), (0, y, zr + .3), .04, 'under', 2)
        for x in xs:
            axlebox(m, x, y, zr)
            box(m, (.36, .14, .5), (x, y + sd * .04, zr + .02), 'under')
            coil(m, (x - .3, y, zr + .12), .1, .26, 4, .026); coil(m, (x + .3, y, zr + .12), .1, .26, 4, .026)
            box(m, (.22, .16, .2), (x + wb * .45, y + sd * .1, zr + .1), 'under')    # brake cylinder
        for x in (-Lf / 2 + .2, Lf / 2 - .2):
            rbox(m, (.4, .3, .5), (x, y - sd * .05, zr + .55), .05, 'under', 2)       # sand box
        member(m, (-Lf / 2 + .5, y + sd * .1, zr + .1), (-Lf / 2 + 1.2, y + sd * .12, zr + .45), .05, .05, 'yellow')
    for x in xs:
        tube(m, (x + .45, -.45, zr), (x + .45, .45, zr), .4, 20, 'under', up=(1, 0, 0))     # traction motor
    for x in (-Lf / 2 + .25, Lf / 2 - .25):
        member(m, (x, -y0, zr + .3), (x, y0, zr + .3), .25, .3, 'under')
    return m


def k_truck_small(wb=1.8, r=.33, gauge=1.435):
    """Tram / light rail bogie (small wheels, resilient wheel look, compact frame, track brake magnets)."""
    m = RSMesh(); g2 = gauge / 2 + .035; y0 = g2 + .1; zr = r
    for sd in (1, -1):
        y = sd * y0
        rbox(m, (wb + .7, .13, .26), (0, y, zr + .12), .05, 'under', 2)
        for x in (-wb / 2, wb / 2):
            axlebox(m, x, y, zr)
        box(m, (wb - .5, .12, .1), (0, y - sd * .05, .12), 'metal')        # magnetic track brake
        coil(m, (0, y, zr + .26), .1, .14, 3, .025)
    member(m, (0, -y0, zr + .2), (0, y0, zr + .2), .5, .2, 'under')
    rbox(m, (.6, .9, .45), (.0, -.1, zr + .05), .1, 'under', 2)
    return m


# ------------------------------------------------------------------ pantograph (single arm), cab lamps
def k_panto_base():
    m = RSMesh()
    for x in (-.55, .55):
        for y in (-.42, .42):
            tube(m, (x, y, 0), (x, y, .36), .07, 12, 'metal')
            for k in range(4):
                tube(m, (x, y, .05 + k * .08), (x, y, .08 + k * .08), .11, 16, 'yellow' if False else 'frame')
    for y in (-.42, .42):
        member(m, (-.75, y, .38), (.75, y, .38), .09, .07, 'metal')
    for x in (-.65, .65):
        member(m, (x, -.5, .38), (x, .5, .38), .08, .07, 'metal')
    box(m, (.35, .5, .16), (-.45, 0, .45), 'metal')                      # air cylinder / damper
    tube(m, (-.6, 0, .45), (.1, 0, .45), .05, 8, 'metal')
    return m


def k_panto_lower(a=1.72):
    m = RSMesh()
    tube(m, (0, -.38, 0), (0, .38, 0), .045, 10, 'metal', up=(1, 0, 0))
    for y in (-.3, .3):
        polytube(m, [(0, y, 0), (a * .5, y * .4, .02), (a, 0, 0)], .035, 8, 'metal')
    member(m, (a * .5, -.14, .02), (a * .5, .14, .02), .04, .04, 'metal')
    tube(m, (.05, 0, -.03), (a * .9, 0, -.05), .012, 6, 'metal')        # push rod
    return m


def k_panto_upper(b=1.82):
    m = RSMesh()
    tube(m, (0, -.06, 0), (0, .06, 0), .05, 10, 'metal', up=(1, 0, 0))
    polytube(m, [(0, 0, 0), (b * .55, 0, .0), (b, 0, 0)], .028, 8, 'metal')
    for y in (-.2, .2):
        tube(m, (b * .7, 0, 0), (b, y, 0), .012, 6, 'metal')
    return m


def k_panto_head(width=1.95):
    """Collector head (two carbon strips with horns); origin at the head pivot, strips 0.12 m above."""
    m = RSMesh()
    member(m, (0, -.4, .0), (0, .4, .0), .06, .04, 'metal')
    for x in (-.17, .17):
        member(m, (x, -width * .38, .1), (x, width * .38, .1), .06, .035, 'metal')
        member(m, (x, -width * .38, .135), (x, width * .38, .135), .045, .025, 'frame')      # carbon strip
        for sd in (1, -1):
            polytube(m, [(x, sd * width * .38, .1), (x, sd * width * .47, .06), (x, sd * width * .5, -.05)], .016, 6, 'metal')
    for sd in (1, -1):
        member(m, (0, sd * .32, 0), (-.17, sd * .32, .1), .03, .03, 'metal'); member(m, (0, sd * .32, 0), (.17, sd * .32, .1), .03, .03, 'metal')
    return m


def panto_pose(z_base, target, a=1.72, b=1.82, head_dx=.05):
    """Single-arm IK in the car frame (pivot at x=0 of the base): returns (lower pitch, knee x/z, upper pitch, head x/z)."""
    p0 = np.array([-.55, z_base + .45])                        # lower-arm pivot (rear of the frame)
    h = np.array([head_dx, target - .135])                   # head pivot (strips touch the wire at `target`)
    d = h - p0; D = float(np.linalg.norm(d))
    D = min(max(D, abs(a - b) + 1e-3), a + b - 1e-3)
    al = math.atan2(d[1], d[0]); be = math.acos((a * a + D * D - b * b) / (2 * a * D))
    t1 = al - be                                             # knee forward (+x)
    k = p0 + a * np.array([math.cos(t1), math.sin(t1)])
    t2 = math.atan2(h[1] - k[1], h[0] - k[0])
    return dict(pivot=(float(p0[0]), float(p0[1])), lower=t1, knee=(float(k[0]), float(k[1])), upper=t2, head=(float(h[0]), float(h[1])))


# ------------------------------------------------------------------ car builders
def _cab_lamps(W, z_head, z_tail, kind='eu'):
    """Lamp cells for an end cap (half-widths in |y|)."""
    hw = W / 2
    if kind == 'na':
        return [dict(y0=hw - .5, y1=hw - .3, z0=z_head, z1=z_head + .2, slot='lamp_head', inset=.02),
                dict(y0=hw - .28, y1=hw - .14, z0=z_head, z1=z_head + .2, slot='lamp_tail', inset=.02)]
    return [dict(y0=hw - .62, y1=hw - .36, z0=z_head, z1=z_head + .16, slot='lamp_head', inset=.02),
            dict(y0=hw - .33, y1=hw - .2, z0=z_head, z1=z_head + .16, slot='lamp_tail', inset=.02)]


def emu_car(cab=True, L=26.0, W=2.9, H=4.05, zb=.98, floor=1.15, doors=2, door_w=1.35, win_w=1.55, pitch=2.05, nose=2.6, style='eu',
            low=False, seed=3, dmu=False):
    """Electric / diesel multiple unit car (regional / commuter), optional cab at +x."""
    m = RSMesh()
    zw0, zw1 = (1.78, 2.72) if not low else (1.05, 2.45)
    zc = 3.12 if not low else 2.82
    sec = Section(W, H, zb, floor + .7, zc, tumble=.06 if not low else .03, tilt=2.4, roof_n=2.4 if style == 'eu' else 2.0, nroof=12)
    hl = L / 2
    feats = []
    dz0, dz1 = zb + .06, (3.0 if not low else 2.6)
    door_xs = [(-hl + L * (k + .5) / doors) for k in range(doors)] if doors > 1 else [0.]
    if cab:
        door_xs = [x - .6 for x in door_xs]
    for x in door_xs:
        feats += door(x, door_w, dz0, dz1, 2, win=(zw0 - .1 if not low else 1.0, zw1), margin=.12)
    xcab = hl - nose - .7 if cab else hl - .4
    skip = [(x - door_w / 2 - .25, x + door_w / 2 + .25) for x in door_xs]
    if cab:
        skip.append((xcab - .3, hl))
        # cab side window + cab door
        feats += [dict(x0=xcab - .95, x1=xcab - .15, z0=zw0, z1=zw1 + .05, slot='window', inset=.02)]
        feats += [dict(x0=xcab - 1.0, x1=xcab - .1, z0=zw0 - .05, z1=zw1 + .1, slot='frame', inset=0.)]
        feats += door(xcab - 1.65, .6, dz0 + .1, dz1, 1, win=(zw0, zw1), margin=.08, gap=.018)
        skip.append((xcab - 2.1, xcab))
    win, frm = windows_row(-hl + .5, (xcab - 2.2) if cab else hl - .5, zw0, zw1, win_w, pitch, skip=skip)
    feats = feats + win + frm
    if style == 'na':
        nose_spec = EndSpec('cab', Lp=.08, ep=2, corner=.22, rake=8, z_rake=zw0 - .2, top_r=.3, chin=10, z_chin=.95,
                            ws=dict(y=W / 2 - .35, z0=zw0 + .08, z1=zw1 + .3, frame=.05, inset=.03), K=8,
                            lamps=_cab_lamps(W, 1.35, 1.35, 'na'), sign=dict(y=.55, z0=zw1 + .42, z1=zw1 + .62))
    else:
        nose_spec = EndSpec('cab', Lp=nose * .38, ep=2.6, corner=.45, rake=26, z_rake=1.75, top_r=.5, chin=18, z_chin=.9,
                            ws=dict(y=W / 2 - .3, z0=1.95 if not low else 1.55, z1=zc - .02, frame=.05, inset=.03), K=16,
                            lamps=_cab_lamps(W, 1.32 if not low else .95, 1.32, 'eu'), sign=dict(y=.62, z0=zc + .05, z1=zc + .27))
    front = nose_spec if cab else EndSpec('flat', corner=.1, top_r=.15)
    rear = EndSpec('flat', corner=.1, top_r=.15)
    info = shell(m, L, sec, front, rear, feats)
    zb_ = zb
    # underframe, skirts, couplers, gangways
    bc = hl - (3.1 if not cab else max(3.1, nose + .6))
    underframe_boxes(m, -bc + 1.8, bc - 1.8, zb_, W, seed=seed, skirt=style == 'eu')
    if cab:
        scharfenberg(m, info['cap_x'](front, 0, 1.03, 1) - .1, 1, 1.03)
        # cab skirt / obstacle deflector
        if style == 'eu':
            xd = info['cap_x'](front, 0, zb + .05, 1) - .25
            member(m, (xd, -W / 2 + .35, .32), (xd, W / 2 - .35, .32), .05, .3, 'under')
        xw = info['cap_x'](front, 0, (front.ws['z0'] + front.ws['z1']) / 2, 1)
        for y in (-.45, .45):
            wiper(m, (xw + .05, y, front.ws['z0'] + .05), .8, 70 if y > 0 else 110)
    else:
        gangway(m, hl, 1, w=1.9, z0=zb_ + .2, z1=zw1 + .45)
    gangway(m, -hl, -1, w=1.9, z0=zb_ + .2, z1=zw1 + .45)
    # roof equipment
    if dmu:
        for x in (-hl * .4, hl * .3):
            rbox(m, (2.4, 1.4, .36), (x, 0, H + .1), .1, 'grille', 2, zone=2)
        tube(m, (-hl * .1, .5, H - .05), (-hl * .1, .5, H + .55), .08, 10, 'metal')
    else:
        roof_ac(m, -hl * .45, W, H)
        if not cab:
            roof_ac(m, hl * .45, W, H)
    return m, dict(bogie_half=bc, pitch=L + .5 * 2 if True else L, hl=hl, roof=H, floor=floor,
                   panto_x=[] if (cab or dmu) else [hl * .08], zw=(zw0, zw1), zs=(zb + .55, zb + .75))


def loco_carbody(L=19.6, W=2.98, H=4.1, zb=1.15, cabs=2, nose=1.6, seed=5, electric=True, na=False):
    """Carbody locomotive (electric or diesel), cabs at both ends, side grilles, roof equipment."""
    m = RSMesh(); hl = L / 2
    zc = 3.35
    sec = Section(W, H, zb, 2.2, zc, tumble=.05, tilt=2.5, roof_n=3.0, nroof=12)
    feats = []
    zw0, zw1 = 2.55, 3.2
    # cab side windows + doors at each end
    for sgn in (1, -1):
        xc = sgn * (hl - nose - .55)
        feats += [dict(x0=xc - .5, x1=xc + .5, z0=zw0, z1=zw1, slot='window', inset=.02),
                  dict(x0=xc - .55, x1=xc + .55, z0=zw0 - .05, z1=zw1 + .05, slot='frame', inset=0.)]
        feats += door(xc - sgn * 1.25, .65, 1.25, 3.25, 1, win=(zw0, zw1), margin=.09, gap=.018)
    # machine-room grilles + small windows along the side
    gx0, gx1 = -hl + nose + 2.4, hl - nose - 2.4
    n = 5
    for k in range(n):
        a = gx0 + (gx1 - gx0) * k / n + .15; b = gx0 + (gx1 - gx0) * (k + 1) / n - .15
        if k % 2 == 0:
            feats += [dict(x0=a, x1=b, z0=1.85, z1=3.05, slot='grille', inset=.02),
                      dict(x0=a - .04, x1=b + .04, z0=1.81, z1=3.09, slot='frame', inset=0.)]
        else:
            feats += [dict(x0=a + .3, x1=b - .3, z0=2.45, z1=3.0, slot='window', inset=.02),
                      dict(x0=a + .26, x1=b - .26, z0=2.41, z1=3.04, slot='frame', inset=0.)]
    spec = EndSpec('cab', Lp=nose * .3, ep=2.5, corner=.4, rake=22 if not na else 12, z_rake=2.15, top_r=.4, chin=14, z_chin=1.1,
                   ws=dict(y=W / 2 - .32, z0=2.45, z1=3.28, frame=.06, inset=.03), K=14,
                   lamps=_cab_lamps(W, 1.55, 1.55, 'na' if na else 'eu'), sign=None)
    info = shell(m, L, sec, spec, EndSpec(**{**spec.__dict__}) if cabs == 2 else EndSpec('flat'), feats)
    bc = hl - 4.1
    underframe_boxes(m, -bc + 1.6, bc - 1.6, zb, W, seed=seed)
    box(m, (L - .4, W - .05, .25), (0, 0, zb - .12), 'under')
    for sgn in (1, -1):
        x_end = info['cap_x'](spec, 0, 1.0, sgn) if True else hl
        member(m, (sgn * (hl - .3), -W / 2 + .2, .25), (sgn * (hl - .3), W / 2 - .2, .25), .1, .3, 'under')   # pilot
        handrail_v(m, sgn * (hl - nose - 1.25 - .45), W / 2 + .02, 1.4, 3.0)
        handrail_v(m, sgn * (hl - nose - 1.25 - .45), -W / 2 - .02, 1.4, 3.0)
        for y in (-1, 1):
            box(m, (.4, .25, .05), (sgn * (hl - nose - 1.25), y * (W / 2 - .1), .95), 'metal')
    if electric:
        # main transformer / breaker, roof conductors, insulators, roof wells for the pantographs
        for x in (-1.0, 1.0):
            tube(m, (x * .6, 0, H), (x * .6, 0, H + .3), .07, 10, 'frame')
        tube(m, (-hl * .45, .3, H + .32), (hl * .45, .3, H + .32), .03, 8, 'metal')
        rbox(m, (2.2, 1.2, .3), (0, 0, H + .05), .08, 'roof', 2, zone=2)
    else:
        for x in (-2.0, -.5):
            tube(m, (x, 0, H - .1), (x, 0, H + .35), .16, 12, 'gap')
        rbox(m, (4.5, 1.8, .25), (hl * .35, 0, H + .02), .1, 'grille', 2, zone=2)
    return m, dict(bogie_half=bc, pitch=L + 1.4, hl=hl, roof=H, floor=zb + .2, panto_x=[-hl * .42, hl * .42] if electric else [],
                   zw=(zw0, zw1), zs=(1.55, 1.75))


def loco_hood_na(seed=7):
    """North American road diesel (wide-nose safety cab, long hood with radiator section, C-C trucks)."""
    m = RSMesh(); L = 22.3; hl = L / 2; deck = 1.62; W = 3.1
    # frame / walkway deck and sills
    rbox(m, (L - .5, W, .32), (0, 0, deck - .16), .03, 'body', 1)
    box(m, (L - .7, W - .5, .3), (0, 0, deck - .45), 'under')
    # fuel tank between trucks (rounded)
    rbox(m, (8.2, 2.7, .95), (-.4, 0, .95), .35, 'under', 4)
    # long hood (rear) with radiator section, dynamic brake blister, exhaust stacks, fan housings
    hood_w = 2.42; hood_top = 4.62
    rbox(m, (12.2, hood_w, hood_top - deck), (-3.9, 0, (deck + hood_top) / 2), .22, 'body', 4)
    rbox(m, (3.6, W - .12, 4.78 - deck), (-hl + 2.3, 0, (deck + 4.78) / 2), .1, 'body', 3)
    for k in range(3):      # radiator fans
        tube(m, (-hl + 1.1 + k * 1.2, 0, 4.78), (-hl + 1.1 + k * 1.2, 0, 4.86), .52, 24, 'grille', zone=2)
    for sd in (1, -1):      # radiator grilles + engine-room doors + louvres
        box(m, (3.4, .02, .9), (-hl + 2.3, sd * (W / 2 - .05), 4.2), 'grille')
        for k in range(9):
            x0 = -9.6 + k * 1.15
            box(m, (1.05, .015, 2.35), (x0 + .55, sd * (hood_w / 2 + .005), deck + 1.38), 'door')
            box(m, (.02, .03, 2.35), (x0 + 1.1, sd * (hood_w / 2 + .01), deck + 1.38), 'gap')
            if k % 3 == 1:
                box(m, (.7, .02, .45), (x0 + .55, sd * (hood_w / 2 + .012), deck + 2.3), 'grille')
    rbox(m, (2.6, hood_w + .1, .3), (.6, 0, hood_top + .1), .1, 'grille', 2, zone=2)       # dynamic brake
    for x in (-3.6, -2.9):
        rbox(m, (.5, .32, .3), (x, 0, hood_top + .1), .06, 'gap', 2)                       # exhaust stacks
    # cab (full width) + wide nose
    xc0, xc1 = 2.6, 6.4; cab_top = 4.75
    cab = RSMesh()
    rbox(cab, (xc1 - xc0, W - .1, cab_top - deck), ((xc0 + xc1) / 2, 0, (deck + cab_top) / 2), .12, 'body', 3)
    m.merge(cab)
    for sd in (1, -1):
        box(m, (1.1, .02, .75), (xc0 + 2.6, sd * (W / 2 - .04), 3.85), 'window')
        box(m, (1.2, .025, .85), (xc0 + 2.6, sd * (W / 2 - .05), 3.85), 'frame')
        box(m, (.8, .02, .75), (xc0 + 1.2, sd * (W / 2 - .04), 3.85), 'window')
        box(m, (.9, .025, .85), (xc0 + 1.2, sd * (W / 2 - .05), 3.85), 'frame')
    # windscreen (two panes on the sloped cab front)
    for y in (-.62, .62):
        box(m, (.03, 1.0, .72), (xc1 + .005, y, 4.0), 'window'); box(m, (.035, 1.1, .82), (xc1 - .002, y, 4.0), 'frame')
    # nose: sloped hood in front of the cab (crash posts)
    nose = [(xc1, deck), (hl - .25, deck), (hl - .25, 2.55), (hl - .9, 3.25), (xc1, 3.45)]
    extrude_y(m, nose, -(W - .3) / 2, (W - .3) / 2, 'body')
    for y in (-.3, .3):                                         # headlights on the nose + number boards
        box(m, (.05, .16, .16), (hl - .62, y, 3.02), 'lamp_head', zone=1)
    for y in (-.95, .95):
        box(m, (.04, .5, .18), (hl - .7, y, 2.95), 'sign', zone=1)
    box(m, (.04, .9, .22), (xc1 + .02, 0, 4.58), 'sign')
    # pilot / plow + ditch lights, steps, handrails, horn, sunshades
    for sgn in (1, -1):
        xe = sgn * (hl - .1)
        # pilot: sloped plate between the step wells, anticlimber at deck level, snow plow, ditch lights, steps
        xs_ = xe - sgn * .25
        pil = [(xs_, .55), (xs_, 1.4), (xs_ + sgn * .32, 1.4), (xs_ + sgn * .38, .55)]
        if sgn < 0:
            pil = pil[::-1]
        extrude_y(m, pil, -(W - 1.25) / 2, (W - 1.25) / 2, 'body', zone=1)
        box(m, (.22, W - .1, .2), (xe + sgn * .05, 0, deck - .08), 'body', zone=1)                        # anticlimber
        v = [(xs_ + sgn * .2, -1.0, .55), (xs_ + sgn * .2, 1.0, .55), (xs_ + sgn * .65, .25, .14), (xs_ + sgn * .65, -.25, .14),
             (xs_ + sgn * .5, -1.3, .3), (xs_ + sgn * .5, 1.3, .3)]
        m.add(v, [(0, 1, 2, 3) if sgn > 0 else (3, 2, 1, 0), (4, 0, 3) if sgn > 0 else (3, 0, 4), (1, 5, 2) if sgn > 0 else (2, 5, 1)], 'under')   # plow
        for y in (-1.25, 1.25):
            box(m, (.4, .06, .95), (xe - sgn * .2, y + (.27 if y > 0 else -.27), .9), 'body')                 # step well side plate
            box(m, (.07, .2, .14), (xe + sgn * .13, y * .92, 1.3), 'lamp_head' if sgn > 0 else 'lamp_tail', zone=1)   # ditch light
            for k in range(3):
                box(m, (.36, .42, .035), (xe - sgn * .22, y, .55 + k * .3), 'metal')
            handrail_v(m, xe - sgn * .02, y * 1.1, .5, deck + 1.0, 'yellow')
        knuckle(m, xe + sgn * .2, sgn, .88, .45)
    for sd in (1, -1):                                           # walkway handrails along the hood
        y = sd * (W / 2 - .08)
        for x in np.arange(-hl + .6, hl - .4, 1.6):
            if xc0 - .2 < x < xc1 + .2:
                continue
            tube(m, (x, y, deck), (x, y, deck + 1.05), .018, 6, 'yellow')
        tube(m, (-hl + .6, y, deck + 1.02), (xc0 - .3, y, deck + 1.02), .02, 6, 'yellow')
        tube(m, (xc1 + .2, y, deck + 1.02), (hl - .5, y, deck + 1.02), .02, 6, 'yellow')
        box(m, (1.2, .12, .03), (xc0 + 1.9, sd * (W / 2 + .03), 4.35), 'body')               # sunshade
    tube(m, (xc0 + 1.0, .5, cab_top), (xc0 + 1.0, .5, cab_top + .25), .04, 8, 'metal')
    for k in range(3):
        tube(m, (xc0 + 1.0 + k * .05, .5 + (k - 1) * .12, cab_top + .25), (xc0 + 1.25 + k * .1, .5 + (k - 1) * .12, cab_top + .3), .045, 10, 'metal')
    return m, dict(bogie_half=7.1, pitch=L + .9, hl=hl, roof=4.75, floor=deck, panto_x=[], zw=(3.5, 4.3), zs=(deck - .3, deck))


def bilevel(cab=False, L=25.9, W=3.05, H=4.85, seed=9):
    """North American multilevel / bilevel coach (low centre well with lower deck, upper deck windows), optional cab."""
    m = RSMesh(); hl = L / 2; zb = 1.2
    sec = Section(W, H, zb, 2.6, 4.2, tumble=.0, tilt=3.5, roof_n=2.2, nroof=12)
    feats = []
    zu0, zu1 = 3.05, 3.9
    ends = hl - 2.9
    win, frm = windows_row(-ends + .4, ends - .4, zu0, zu1, 1.5, 1.95, frame=.035)
    feats += win + frm
    for sgn in (1, -1):                                   # vestibule doors near the ends (mid level)
        feats += door(sgn * (hl - 1.75), 1.25, zb + .08, 3.4, 2, win=(2.0, 2.9), margin=.1)
        feats += [dict(x0=sgn * (hl - 1.75) - .3, x1=sgn * (hl - 1.75) + .3, z0=3.6, z1=4.0, slot='window', inset=.02)]
    front = EndSpec('cab', Lp=.1, ep=2, corner=.25, rake=10, z_rake=2.9, top_r=.45, chin=0, ws=dict(y=W / 2 - .45, z0=3.05, z1=3.95, frame=.05, inset=.03),
                    K=8, lamps=_cab_lamps(W, 1.55, 1.55, 'na'), sign=dict(y=.6, z0=4.1, z1=4.32)) if cab else EndSpec('flat', corner=.12, top_r=.25)
    info = shell(m, L, sec, front, EndSpec('flat', corner=.12, top_r=.25), feats)
    # lower well (separate shell between the trucks) with lower-deck windows
    wl = (hl - 4.2) * 2
    sec2 = Section(W - .04, 1.32, .42, 1.0, 1.3, tumble=.05, tilt=0., roof_n=6, nroof=3)
    f2 = []
    w2, fr2 = windows_row(-wl / 2 + .5, wl / 2 - .5, .78, 1.22, 1.5, 1.95, frame=.035)
    f2 += w2 + fr2
    shell(m, wl, sec2, EndSpec('flat', corner=.05, top_r=.0, K=2), EndSpec('flat', corner=.05, top_r=0., K=2), f2)
    underframe_boxes(m, -wl / 2 + .2, -wl / 2 + 1.6, zb, W, seed=seed)
    gangway(m, -hl, -1, w=1.4, z0=1.3, z1=3.4)
    if cab:
        knuckle(m, hl + .05, 1, .88, .4)
        member(m, (hl - .3, -W / 2 + .3, .3), (hl - .3, W / 2 - .3, .3), .1, .35, 'under')
    else:
        gangway(m, hl, 1, w=1.4, z0=1.3, z1=3.4)
    roof_ac(m, 0., W, H, L=2.6, h=.3)
    return m, dict(bogie_half=hl - 2.9, pitch=L + .9, hl=hl, roof=H, floor=zb, panto_x=[], zw=(zu0, zu1), zs=(1.35, 1.6))


def coach(L=26.4, W=2.85, H=4.05, zb=1.0, style='ic', cab=False, seed=11):
    """Loco-hauled single-level coach (intercity / regional; 'na' = stainless fluted, small windows)."""
    m = RSMesh(); hl = L / 2
    zw0, zw1 = (1.85, 2.7) if style != 'na' else (1.95, 2.75)
    sec = Section(W, H, zb, 1.75, 3.1, tumble=.12 if style == 'na' else .07, tilt=3 if style == 'na' else 2, roof_n=2.0 if style == 'na' else 2.6, nroof=12)
    feats = []
    for sgn in (1, -1):
        feats += door(sgn * (hl - 1.25), .82 if style != 'na' else .9, zb + .08, 3.0, 1, win=(zw0, zw1 - .05), margin=.12, gap=.02)
    w = 1.22 if style == 'ic' else (.95 if style == 'na' else 1.5)
    pitch = 1.95 if style == 'ic' else (1.25 if style == 'na' else 2.0)
    win, frm = windows_row(-hl + 2.3, hl - 2.3, zw0, zw1, w, pitch, frame=.04)
    feats += win + frm
    front = EndSpec('cab', Lp=.35, ep=2.4, corner=.35, rake=14, z_rake=1.9, top_r=.45, chin=12, z_chin=.9,
                    ws=dict(y=W / 2 - .35, z0=2.0, z1=2.95, frame=.05, inset=.03), K=12, lamps=_cab_lamps(W, 1.3, 1.3), sign=dict(y=.6, z0=3.1, z1=3.3)) \
        if cab else EndSpec('flat', corner=.12, top_r=.2)
    info = shell(m, L, sec, front, EndSpec('flat', corner=.12, top_r=.2), feats)
    bc = hl - 2.6
    underframe_boxes(m, -bc + 1.8, bc - 1.8, zb, W, seed=seed)
    gangway(m, -hl, -1, w=1.3, z0=zb + .1, z1=3.05)
    if not cab:
        gangway(m, hl, 1, w=1.3, z0=zb + .1, z1=3.05)
    else:
        scharfenberg(m, hl + .1, 1, 1.05) if style != 'na' else knuckle(m, hl + .05, 1)
    roof_ac(m, -hl * .5, W, H, L=2.4, h=.3); roof_ac(m, hl * .5, W, H, L=2.4, h=.3)
    return m, dict(bogie_half=bc, pitch=L + .9, hl=hl, roof=H, floor=zb + .2, panto_x=[], zw=(zw0, zw1), zs=(zb + .45, zb + .62))


def hs_car(end=True, L=25.0, W=2.95, H=3.88, zb=.72, seed=13):
    """High-speed set: end car with a long aerodynamic nose, or an intermediate trailer (low skirts, small windows)."""
    m = RSMesh(); hl = L / 2
    zw0, zw1 = 1.55, 2.3
    sec = Section(W, H, zb, 1.45, 2.95, tumble=.18, tilt=4, roof_n=2.1, nroof=18 if end else 12)
    feats = []
    if end:
        Ln = 8.5
        feats += door(-hl + 1.4, .85, zb + .4, 2.65, 1, win=(zw0 + .05, zw1 - .1), margin=.12, gap=.018)
        win, frm = windows_row(-hl + 2.3, hl - Ln - 2.2, zw0, zw1, .9, 1.25, frame=.03)
        feats += win + frm
        front = EndSpec('cab', Lp=3.0, ep=2.0, corner=.2, Lz=7.6, ez=1.5, z_nose=.95, top_r=0., K=26,
                        ws=dict(y=.78, z0=2.25, z1=2.85, frame=.05, inset=.025),
                        lamps=[dict(y0=.42, y1=.82, z0=1.18, z1=1.36, slot='lamp_head', inset=.02),
                               dict(y0=.84, y1=1.0, z0=1.18, z1=1.36, slot='lamp_tail', inset=.02)])
    else:
        for sgn in (1, -1):
            feats += door(sgn * (hl - 1.4), .85, zb + .4, 2.65, 1, win=(zw0 + .05, zw1 - .1), margin=.12, gap=.018)
        win, frm = windows_row(-hl + 2.3, hl - 2.3, zw0, zw1, .9, 1.25, frame=.03)
        feats += win + frm
        front = EndSpec('flat', corner=.25, top_r=.3)
    info = shell(m, L, sec, front, EndSpec('flat', corner=.25, top_r=.3), feats)
    bc = hl - 2.8 if not end else hl - 3.0
    box(m, (2 * bc - 4.0, W - .4, .3), (-.0 if not end else -1.0, 0, zb - .15), 'under')
    gangway(m, -hl, -1, w=1.4, z0=zb + .5, z1=2.85, depth=.32)
    if not end:
        gangway(m, hl, 1, w=1.4, z0=zb + .5, z1=2.85, depth=.32)
    rbox(m, (6, 1.6, .18), (-hl * .2, 0, H - .02), .08, 'roof', 2, zone=2)
    return m, dict(bogie_half=bc, pitch=L + .65, hl=hl, roof=H, floor=zb + .5, panto_x=[-hl * .55] if end else [], zw=(zw0, zw1), zs=(zb + .25, zb + .45))


def metro_car(cab=True, L=19.5, W=2.85, H=3.7, zb=.92, doors=3, seed=15):
    m = RSMesh(); hl = L / 2
    zw0, zw1 = 1.75, 2.62
    sec = Section(W, H, zb, 1.55, 2.95, tumble=.04, tilt=2.5, roof_n=3.2, nroof=10)
    feats = []
    xs = [(-hl + .5 + (L - 1.0 - (.8 if cab else 0)) * (k + .5) / doors) for k in range(doors)]
    for x in xs:
        feats += door(x, 1.4, zb + .05, 2.98, 2, win=(zw0 - .2, zw1), margin=.1)
    skip = [(x - 1.0, x + 1.0) for x in xs]
    win, frm = windows_row(-hl + .5, hl - (1.6 if cab else .5), zw0, zw1, 1.2, 1.45, skip=skip, frame=.03)
    feats += win + frm
    front = EndSpec('cab', Lp=.15, ep=2.5, corner=.3, rake=6, z_rake=1.7, top_r=.35, ws=dict(y=W / 2 - .3, z0=1.75, z1=2.85, frame=.05, inset=.03),
                    K=8, lamps=_cab_lamps(W, 1.2, 1.2), sign=dict(y=.55, z0=2.98, z1=3.18)) if cab else EndSpec('flat', corner=.1, top_r=.2)
    info = shell(m, L, sec, front, EndSpec('flat', corner=.1, top_r=.2), feats)
    bc = hl - 2.3
    underframe_boxes(m, -bc + 1.6, bc - 1.6, zb, W, seed=seed)
    gangway(m, -hl, -1, w=1.5, z0=zb + .1, z1=2.9, depth=.3)
    if cab:
        scharfenberg(m, hl + .05, 1, .95, .55)
        member(m, (hl - .2, -W / 2 + .3, .25), (hl - .2, W / 2 - .3, .25), .08, .3, 'under')
    else:
        gangway(m, hl, 1, w=1.5, z0=zb + .1, z1=2.9, depth=.3)
    roof_ac(m, 0, W, H, L=2.8, h=.32)
    return m, dict(bogie_half=bc, pitch=L + .6, hl=hl, roof=H, floor=zb + .2, panto_x=[], zw=(zw0, zw1), zs=(zb + .3, zb + .5))


def lrv_section(cab=True, L=11.5, W=2.65, H=3.42, zb=.32, seed=17, tram=False):
    """Low-floor light rail / tram module (large windows, low doors, roof equipment pods); cab at +x when cab."""
    m = RSMesh(); hl = L / 2
    zw0, zw1 = (1.05, 2.45) if not tram else (.95, 2.4)
    sec = Section(W, H, zb, 1.0, 2.75, tumble=.03, tilt=3.0, roof_n=2.8, nroof=10)
    feats = []
    nd = 1 if L < 8 else 2
    xs = [(-hl + 1.0 + (L - 2.0 - (1.4 if cab else 0)) * (k + .5) / nd) for k in range(nd)]
    for x in xs:
        feats += door(x, 1.3, zb + .03, 2.55, 2, win=(.75, zw1), margin=.09)
    skip = [(x - .95, x + .95) for x in xs]
    win, frm = windows_row(-hl + .35, hl - (1.9 if cab else .35), zw0, zw1, 1.35, 1.6, skip=skip, frame=.04)
    feats += win + frm
    front = EndSpec('cab', Lp=.9, ep=2.2, corner=.6, rake=24, z_rake=1.6, top_r=.45, chin=8, z_chin=.6,
                    ws=dict(y=W / 2 - .2, z0=1.05, z1=2.7, frame=.05, inset=.03), K=14,
                    lamps=_cab_lamps(W, .72, .72), sign=dict(y=.6, z0=2.78, z1=2.98)) if cab else EndSpec('flat', corner=.06, top_r=.15)
    info = shell(m, L, sec, front, EndSpec('flat', corner=.06, top_r=.15), feats)
    # articulation bellows at the rear end, roof equipment fairing
    gangway(m, -hl, -1, w=2.0, z0=zb + .1, z1=2.7, depth=.25, folds=5)
    if not cab:
        gangway(m, hl, 1, w=2.0, z0=zb + .1, z1=2.7, depth=.25, folds=5)
    rbox(m, (L * .6, W * .82, .35), (-L * .08, 0, H + .05), .15, 'body', 3, zone=2)
    if cab:
        scharfenberg(m, hl - .1, 1, .55, .3)
    return m, dict(bogie_half=hl - 1.9, pitch=L + .5, hl=hl, roof=H + .4, floor=.35, panto_x=[] if cab else [0.], zw=(zw0, zw1), zs=(.5, .7))


# ------------------------------------------------------------------ freight
def boxcar(L=17.4, W=3.15, H=4.6, seed=21, reefer=False):
    m = RSMesh(); hl = L / 2; zb = 1.15
    box(m, (L - .7, W, H - zb), (0, 0, (zb + H) / 2), 'freight')
    rbox(m, (L - .6, W + .02, .12), (0, 0, H + .03), .05, 'freight', 2)       # roof edge
    for k in range(int((L - 1) / .5)):                                          # roof panels ribs
        box(m, (.05, W - .1, .03), (-hl + .65 + k * .5, 0, H + .1), 'freight')
    for sd in (1, -1):
        y = sd * (W / 2 + .03)
        for x in np.arange(-hl + .5, hl - .4, 1.05):                            # exterior posts
            if abs(x) < 1.75:
                continue
            box(m, (.09, .06, H - zb - .1), (x, y, (zb + H) / 2), 'freight')
        # sliding plug door, tracks, locking bars
        box(m, (3.2, .07, H - zb - .35), (0, sd * (W / 2 + .07), (zb + H) / 2 - .05), 'freight')
        for x in (-1.0, 0., 1.0):
            box(m, (.05, .1, H - zb - .5), (x, sd * (W / 2 + .1), (zb + H) / 2), 'metal')
        box(m, (3.6, .12, .08), (.5, sd * (W / 2 + .06), H - .1), 'metal')
        box(m, (3.6, .12, .08), (.5, sd * (W / 2 + .06), zb + .1), 'metal')
        box(m, (L - .7, .08, .28), (0, sd * (W / 2 + .02), zb + .05), 'freight')     # side sill
        for xe in (-hl + .5, hl - .5):                                              # ladders
            for k in range(7):
                box(m, (.4, .05, .03), (xe - np.sign(xe) * .2, sd * (W / 2 + .1), zb + .3 + k * .42), 'metal')
            tube(m, (xe, sd * (W / 2 + .1), zb), (xe, sd * (W / 2 + .1), zb + 3.0), .015, 6, 'metal')
    for sgn in (1, -1):                                                            # end ribs + brake wheel at +x
        for k in range(5):
            box(m, (.07, W - .3, .1), (sgn * (hl - .3), 0, zb + .4 + k * .7), 'freight')
        box(m, (.6, W - .2, .12), (sgn * (hl - .1), 0, zb + .05), 'metal')
    tube(m, (hl - .25, -.6, 3.4), (hl - .15, -.6, 3.4), .3, 16, 'metal', up=(0, 0, 1))
    box(m, (L - 1.6, .4, .45), (0, 0, zb - .25), 'under')                          # centre sill
    box(m, (.6, .5, .4), (2.5, .6, zb - .3), 'under')                             # air reservoir / valve
    tube(m, (-3.5, -.7, zb - .3), (-1.5, -.7, zb - .3), .18, 12, 'under')
    if reefer:
        box(m, (1.2, .3, 1.4), (-hl + 1.2, W / 2 + .05, 3.4), 'grille')
    return m, dict(bogie_half=hl - 2.45, pitch=L + .7, hl=hl, roof=H + .1, floor=zb, panto_x=[], zw=(0, 0), zs=(zb, zb + .3))


def covered_hopper(L=17.7, W=3.18, H=4.65, seed=23):
    m = RSMesh(); hl = L / 2
    # body: vertical lower sides + arched roof, three hopper bays below
    prof = [(-W / 2, 1.9), (W / 2, 1.9), (W / 2, 3.95), (W / 2 - .35, 4.4), (0, H - .02), (-W / 2 + .35, 4.4), (-W / 2, 3.95)]
    extrude_x(m, [(y, z) for y, z in prof], -hl + 1.2, hl - 1.2, 'freight')
    for sgn in (1, -1):    # sloped end sheets
        e = sgn * (hl - 1.2); f = sgn * (hl - .55)
        v = [(e, -W / 2, 3.95), (e, W / 2, 3.95), (f, W / 2, 1.5), (f, -W / 2, 1.5), (e, -W / 2, 1.9), (e, W / 2, 1.9)]
        if sgn > 0:
            m.add(v, [(0, 3, 2, 1), (4, 0, 1, 5), (5, 1, 2), (4, 3, 0)], 'freight')
        else:
            m.add(v, [(0, 1, 2, 3), (4, 5, 1, 0), (5, 2, 1), (4, 0, 3)], 'freight')
    for k in range(3):     # hopper bays (inverted frusta)
        xc = (k - 1) * 4.2
        top = [(xc - 1.9, -W / 2 + .05), (xc + 1.9, -W / 2 + .05), (xc + 1.9, W / 2 - .05), (xc - 1.9, W / 2 - .05)]
        bot = [(xc - .45, -.55), (xc + .45, -.55), (xc + .45, .55), (xc - .45, .55)]
        v = [(x, y, 1.9) for x, y in top] + [(x, y, .72) for x, y in bot]
        m.add(v, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)], 'freight')
        box(m, (1.1, 1.2, .2), (xc, 0, .62), 'metal')
    for sd in (1, -1):
        for x in np.arange(-hl + 1.6, hl - 1.4, 1.4):
            box(m, (.08, .05, 2.0), (x, sd * (W / 2 + .025), 2.95), 'freight')
        box(m, (L - 2.4, .06, .12), (0, sd * (W / 2 + .03), 1.95), 'freight')
    box(m, (L - 3, .55, .06), (0, 0, H + .02), 'metal')                    # running board / trough hatch
    for k in range(10):
        box(m, (.9, .7, .1), (-hl + 2.3 + k * 1.45, 0, H - .04), 'freight')
    for sgn in (1, -1):
        box(m, (1.0, W - .1, .1), (sgn * (hl - .6), 0, 1.35), 'metal')      # end platforms
        member(m, (sgn * (hl - .4), -W / 2 + .1, 1.4), (sgn * (hl - .4), -W / 2 + .1, 4.2), .05, .05, 'metal')
        box(m, (1.6, .4, .5), (sgn * (hl - .9), 0, 1.15), 'under')
    return m, dict(bogie_half=hl - 2.0, pitch=L + .6, hl=hl, roof=H, floor=1.5, panto_x=[], zw=(0, 0), zs=(1.9, 2.1))


def gondola(L=16.6, W=3.2, Hs=2.6, seed=25, open_hopper=False):
    """Open-top car (gondola, or coal hopper with bays): thin walls, visible interior, optional load (attachment)."""
    m = RSMesh(); hl = L / 2; zf = 1.25 if not open_hopper else 1.0
    t = .05
    H = Hs if not open_hopper else 3.85
    for sd in (1, -1):
        box(m, (L - .6, t, H - zf), (0, sd * (W / 2 - t / 2), (zf + H) / 2), 'freight')
        for x in np.arange(-hl + .5, hl - .4, .9):
            box(m, (.1, .08, H - zf), (x, sd * (W / 2 + .03), (zf + H) / 2), 'freight')
        box(m, (L - .6, .1, .12), (0, sd * (W / 2 + .02), H - .04), 'freight')
    for sgn in (1, -1):
        box(m, (t, W, H - zf), (sgn * (hl - .3), 0, (zf + H) / 2), 'freight')
        box(m, (.5, W - .2, .12), (sgn * (hl - .05), 0, zf), 'metal')
    if open_hopper:
        for k in range(3):
            xc = (k - 1) * 4.6
            v = [(xc - 2.1, -W / 2 + .05, 1.9), (xc + 2.1, -W / 2 + .05, 1.9), (xc + 2.1, W / 2 - .05, 1.9), (xc - 2.1, W / 2 - .05, 1.9),
                 (xc - .5, -.6, .7), (xc + .5, -.6, .7), (xc + .5, .6, .7), (xc - .5, .6, .7)]
            m.add(v, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)], 'freight')
            m.add(v, [(4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3)], 'freight')
    else:
        box(m, (L - .6, W - .1, .06), (0, 0, zf + .03), 'freight')
    box(m, (L - 1.4, .4, .45), (0, 0, zf - .25), 'under')
    return m, dict(bogie_half=hl - 2.05, pitch=L + .6, hl=hl, roof=H, floor=zf, panto_x=[], zw=(0, 0), zs=(zf, zf + .3))


def tank_car(L=18.0, r=1.5, seed=27, eu=False):
    m = RSMesh(); hl = L / 2; zc = 1.15 + r + .05 if not eu else 1.25 + r
    Lc = L - 2.0 - 2 * r * .5
    tube(m, (-Lc / 2, 0, zc), (Lc / 2, 0, zc), r, 40, 'freight', caps=False, up=(0, 0, 1))
    for sgn in (1, -1):        # 2:1 ellipsoidal heads
        v = []; seg = 40; rings = 8
        for i in range(rings + 1):
            a = (math.pi / 2) * i / rings
            rr = r * math.cos(a); xx = sgn * (Lc / 2 + r * .5 * math.sin(a))
            for k in range(seg):
                b = 2 * math.pi * k / seg
                v.append((xx, rr * math.cos(b), zc + rr * math.sin(b)))
        f = []
        for i in range(rings):
            for k in range(seg):
                k1 = (k + 1) % seg
                q = (i * seg + k, i * seg + k1, (i + 1) * seg + k1, (i + 1) * seg + k)
                f.append(q if sgn > 0 else q[::-1])
        m.add(v, f, 'freight')
    tube(m, (0, 0, zc + r - .05), (0, 0, zc + r + .35), .45, 24, 'freight')          # manway / valves housing
    tube(m, (0, 0, zc + r + .35), (0, 0, zc + r + .42), .55, 24, 'metal')
    box(m, (2.6, 1.6, .05), (0, 0, zc + r + .05), 'metal')                         # top platform
    for sd in (1, -1):
        for x in (-1.3, 1.3):
            tube(m, (x, sd * .8, zc + r + .05), (x, sd * .8, zc + r + 1.05), .018, 6, 'metal')
        tube(m, (-1.3, sd * .8, zc + r + 1.0), (1.3, sd * .8, zc + r + 1.0), .02, 6, 'metal')
        for k in range(8):                                                            # side ladders
            box(m, (.45, .04, .03), (.0, sd * (r + .08), 1.4 + k * .4), 'metal')
        tube(m, (-.22, sd * (r + .08), 1.2), (-.22, sd * (r + .08), zc + r), .015, 6, 'metal')
        tube(m, (.22, sd * (r + .08), 1.2), (.22, sd * (r + .08), zc + r), .015, 6, 'metal')
        box(m, (L - 3, .05, .2), (0, sd * (r - .1), zc - r * .7), 'metal')            # tank band / walk
    for sgn in (1, -1):        # stub sills + bolsters + end platforms
        box(m, (3.2, .5, .5), (sgn * (hl - 1.6), 0, 1.0), 'under')
        box(m, (1.2, 3.0, .12), (sgn * (hl - .7), 0, 1.25), 'metal')
    tube(m, (-1.0, 0, zc - r + .05), (-1.0, 0, zc - r - .35), .12, 10, 'metal')        # bottom outlet
    return m, dict(bogie_half=hl - 2.3, pitch=L + .6, hl=hl, roof=zc + r + .5, floor=1.2, panto_x=[], zw=(0, 0), zs=(zc - r, zc))


def flatcar(L=18.6, W=2.75, seed=29, well=False, bulkhead=False):
    """Flat / container car; well=True: intermodal well car (deep side sills, well floor at 0.55 m)."""
    m = RSMesh(); hl = L / 2
    if well:
        for sd in (1, -1):
            rbox(m, (L - 4.6, .3, 1.1), (0, sd * (W / 2 + .05), 1.0), .04, 'freight', 2)
            for x in np.arange(-hl + 2.7, hl - 2.5, 1.2):
                box(m, (.06, .06, .9), (x, sd * (W / 2 + .22), 1.0), 'freight')
        box(m, (L - 4.8, W - .2, .1), (0, 0, .52), 'freight')
        for sgn in (1, -1):
            rbox(m, (2.4, W + .4, .7), (sgn * (hl - 1.25), 0, 1.15), .05, 'freight', 2)
    else:
        rbox(m, (L - .5, W, .28), (0, 0, 1.22), .03, 'freight', 1)
        box(m, (L - 1.0, .55, .55), (0, 0, .9), 'under')
        for sd in (1, -1):
            box(m, (L - .5, .08, .4), (0, sd * (W / 2 - .02), 1.12), 'freight')
            for x in np.arange(-hl + 1.0, hl - .8, 2.0):
                box(m, (.12, .1, .1), (x, sd * (W / 2 + .03), 1.3), 'metal')         # stake pockets / spigots
        for sgn in (1, -1):
            if bulkhead:
                box(m, (.25, W, 2.9), (sgn * (hl - .4), 0, 2.8), 'freight')
                for k in range(5):
                    box(m, (.3, W - .2, .06), (sgn * (hl - .4), 0, 1.6 + k * .55), 'metal')
    return m, dict(bogie_half=hl - 2.2 if not well else hl - 1.25, pitch=L + .6, hl=hl, roof=1.35, floor=1.36 if not well else .57, panto_x=[],
                   zw=(0, 0), zs=(.6, 1.3))


def autorack(L=27.4, W=3.2, H=5.95, seed=31):
    m = RSMesh(); hl = L / 2; zb = 1.15
    box(m, (L - .6, W - .1, .35), (0, 0, zb + .17), 'freight')
    for sd in (1, -1):
        y = sd * (W / 2)
        box(m, (L - .8, .05, H - zb - .6), (0, y, (zb + H) / 2 - .1), 'grille')       # perforated side panels
        for x in np.arange(-hl + .5, hl - .3, 1.6):
            box(m, (.12, .08, H - zb - .4), (x, y + sd * .02, (zb + H) / 2 - .05), 'freight')
        box(m, (L - .6, .12, .25), (0, y, H - .25), 'freight')
        box(m, (L - .6, .12, .25), (0, y, zb + .45), 'freight')
    rbox(m, (L - .6, W + .05, .3), (0, 0, H - .08), .1, 'freight', 3)
    for sgn in (1, -1):
        box(m, (.1, W, H - zb - .3), (sgn * (hl - .3), 0, (zb + H) / 2), 'freight')
        for k in range(2):
            box(m, (.04, .02, H - zb - .5), (sgn * (hl - .25), (k - .5) * .02, (zb + H) / 2), 'gap')
    return m, dict(bogie_half=hl - 2.5, pitch=L + .6, hl=hl, roof=H, floor=zb, panto_x=[], zw=(0, 0), zs=(zb, zb + .5))


def k_container(length=12.19, W=2.44, H=2.9):
    """ISO container (corrugated side panels via the container material; corner castings, door bars at -x)."""
    m = RSMesh(); hl = length / 2
    box(m, (length - .1, W - .06, H - .1), (0, 0, H / 2), 'container')
    for x in (-hl + .08, hl - .08):
        for y in (-W / 2 + .08, W / 2 - .08):
            box(m, (.17, .17, H), (x, y, H / 2), 'container')
            for z in (.08, H - .08):
                box(m, (.18, .18, .12), (x, y, z), 'metal')
    for y in (-W / 2 + .08, W / 2 - .08):
        box(m, (length, .16, .16), (0, y, H - .08), 'container'); box(m, (length, .16, .16), (0, y, .08), 'container')
    for k in range(4):                     # door locking bars
        y = (-.75 + k * .5)
        tube(m, (-hl - .02, y, .2), (-hl - .02, y, H - .2), .018, 6, 'metal')
        box(m, (.04, .1, .25), (-hl - .02, y + .05, H * .45), 'metal')
    return m


def k_load(kind='coal', L=14.0, W=2.9):
    m = RSMesh()
    if kind == 'coal':
        nx, ny = 28, 8; v = []; f = []
        rng = np.random.default_rng(5)
        for i in range(nx + 1):
            for j in range(ny + 1):
                x = -L / 2 + L * i / nx; y = -W / 2 + W * j / ny
                hump = .35 * math.cos(math.pi * (i / nx * 3 % 1 - .5)) * math.cos(math.pi * (j / ny - .5)) if 0 < j < ny else 0.
                v.append((x, y, hump + .03 * rng.standard_normal()))
        for i in range(nx):
            for j in range(ny):
                a = i * (ny + 1) + j
                f.append((a, a + ny + 1, a + ny + 2, a + 1))
        m.add(v, f, 'load')
    elif kind == 'lumber':
        for k in range(4):
            rbox(m, (L / 4 - .15, W - .1, 2.4), (-L / 2 + L / 8 + k * L / 4, 0, 1.2), .03, 'load', 1)
            for x in (-L / 16, L / 16):
                box(m, (.04, W + .02, 2.45), (-L / 2 + L / 8 + k * L / 4 + x, 0, 1.2), 'gap')
    elif kind == 'scrap':
        rng = np.random.default_rng(7)
        for k in range(60):
            c = (rng.uniform(-L / 2 + .5, L / 2 - .5), rng.uniform(-W / 2 + .4, W / 2 - .4), rng.uniform(0, .6))
            ax = _frame(rng.standard_normal(3))
            box(m, (rng.uniform(.3, 1.6), rng.uniform(.1, .5), rng.uniform(.05, .4)), c, 'load', ax)
    return m


def k_eot():
    m = RSMesh()
    box(m, (.25, .2, .3), (0, 0, .15), 'yellow'); box(m, (.06, .12, .12), (.0, 0, .38), 'lamp_tail')
    tube(m, (0, 0, .3), (0, 0, .7), .01, 5, 'metal')
    return m


def k_buffers(z=1.06):
    """Side buffers + screw coupling hook; contact faces at x = 0, shanks toward -x (rear end: rotate 180 deg)."""
    m = RSMesh(); buffers(m, -.66, 1, z); return m


def k_coupler_na(z=.88):
    """AAR knuckle coupler + draft gear; knuckle face at x = 0, shank toward -x."""
    m = RSMesh(); knuckle(m, -.75, 1, z, .55); box(m, (.5, .5, .4), (-.95, 0, z), 'under'); return m
