"""Build grass-clump card atlases (v1) for 8 biome grass types.

Blades are drawn procedurally (original, CC0): tapered, curved, V-folded strips with per-blade colour
variation (base green -> blade colour -> dry / tinted tips), rasterised 2x super-sampled with matching
tangent-space normals. Seed heads are drawn procedurally (spikes, panicles, turkey-foot racemes, rush
clusters, cotton-grass) or cut from the CC0 ambientCG Foliage002 / Foliage003 seed-head atlases.
Moss is left to the terrain material (no moss geometry).

Per type two atlases (4 columns each, base of every tuft at the bottom centre of its column):
  T_grass_<type>_Leaf_*     blade tufts       -> material slot M_grass_<type>_Leaf   (masked, two-sided)
  T_grass_<type>_Panicle_*  culms + heads     -> material slot M_grass_<type>_Panicle (masked, two-sided)
Files: *_BaseColor.png (RGBA, alpha = mask, colour edge-padded), *_Normal_GL.png, *_Normal_DX.png.
Entries are merged into data/assets/vegetation_procedural_v1/textures/textures_v1.json.

Usage: .venv\\Scripts\\python.exe tools\\build_grass_textures_v1.py
"""
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_vegetation_textures_v1 as vt  # noqa: E402  (helpers: edge_pad, save_rgba, save_normals, extract_sprites, Canvas, sha)

ROOT = vt.ROOT
OUT = vt.OUT
GENERATOR = 'tools/build_grass_textures_v1.py'
SS = 2  # super-sampling

# colours (linear-ish sRGB 0..1)
G_LAWN = [(.17, .33, .07), (.22, .40, .09), (.26, .45, .12)]
G_MEADOW = [(.24, .40, .10), (.32, .46, .14), (.38, .50, .18), (.28, .42, .16)]
DRY = [(.72, .63, .40), (.66, .55, .33), (.80, .72, .50)]
BRONZE = [(.52, .30, .18), (.58, .36, .20), (.45, .26, .20), (.62, .45, .26)]
PRAIRIE_G = [(.30, .40, .25), (.36, .44, .27), (.42, .46, .28), (.33, .38, .30)]
SAV = [(.78, .64, .38), (.72, .56, .32), (.84, .72, .46), (.66, .52, .30)]
ARID = [(.80, .74, .56), (.74, .70, .55), (.62, .64, .50), (.85, .80, .64)]
ALP_G = [(.40, .48, .20), (.46, .52, .24)]
ALP_D = [(.66, .56, .38), (.72, .62, .44), (.58, .48, .34)]
TUN = [(.36, .38, .16), (.45, .36, .18), (.52, .30, .18), (.40, .42, .20)]
WET = [(.20, .36, .10), (.26, .42, .12), (.30, .46, .16), (.22, .32, .12)]

# per type: column px height (width 512), leaf tuft spec, panicle spec
TYPES = {
    'temperate_lawn': dict(H=512, leaf=dict(h=.12, n=(150, 190), L=(.045, .10), w=(.0014, .0024), spread=16, arch=(.0, .25),
                                             base=.42, cols=G_LAWN, dry=.04, tip=None, blunt=.75, base_col=(.16, .26, .07)),
                           pan=None),
    'temperate_meadow': dict(H=1024, leaf=dict(h=.55, n=(55, 75), L=(.18, .48), w=(.003, .006), spread=22, arch=(.15, .6),
                                                base=.30, cols=G_MEADOW, dry=.15, tip=(DRY, .3), blunt=0, base_col=(.20, .30, .08)),
                             pan=dict(h=.75, kinds=['meadow_heads', 'meadow_heads', 'flowers', 'flowers'])),
    'tallgrass_prairie': dict(H=2048, leaf=dict(h=1.0, n=(95, 125), L=(.30, .95), w=(.003, .0055), spread=17, arch=(.12, .85),
                                                 base=.22, cols=PRAIRIE_G, dry=.25, tip=(BRONZE, .45), blunt=0, base_col=(.30, .30, .18)),
                              pan=dict(h=1.85, kinds=['turkeyfoot', 'turkeyfoot', 'switchgrass', 'switchgrass'])),
    'savanna_tussock': dict(H=1024, leaf=dict(h=.65, n=(60, 80), L=(.2, .6), w=(.002, .004), spread=24, arch=(.3, 1.0),
                                               base=.28, cols=SAV, dry=.7, tip=(DRY, .35), blunt=0, base_col=(.42, .44, .24)),
                            pan=dict(h=1.0, kinds=['themeda', 'themeda', 'savanna_panicle', 'savanna_panicle'])),
    'arid_sparse': dict(H=1024, leaf=dict(h=.38, n=(28, 42), L=(.10, .34), w=(.0012, .0022), spread=28, arch=(.0, .35),
                                           base=.22, cols=ARID, dry=.6, tip=(ARID, .2), blunt=0, base_col=(.55, .52, .40)),
                        pan=dict(h=.45, kinds=['arid_panicle'] * 4)),
    'alpine_tussock': dict(H=512, leaf=dict(h=.26, n=(80, 110), L=(.08, .24), w=(.0015, .0025), spread=30, arch=(.3, 1.1),
                                             base=.25, cols=ALP_G, dry=.45, dry_cols=ALP_D, tip=(ALP_D, .3), blunt=0, base_col=(.30, .28, .16)),
                           pan=dict(h=.32, kinds=['alpine_spike'] * 4)),
    'tundra_sedge': dict(H=512, leaf=dict(h=.11, n=(40, 60), L=(.025, .10), w=(.002, .003), spread=26, arch=(.1, .6),
                                           base=.30, cols=TUN, dry=.25, dry_cols=ALP_D, tip=(BRONZE, .3), blunt=0, base_col=(.30, .28, .14)),
                         pan=dict(h=.18, kinds=['cottongrass', 'cottongrass', 'sedge_spike', 'sedge_spike'])),
    'wetland_sedge': dict(H=2048, leaf=dict(h=1.05, n=(30, 42), L=(.45, 1.0), w=(.005, .009), spread=14, arch=(.1, .6),
                                             base=.20, cols=WET, dry=.1, tip=(DRY, .2), blunt=0, base_col=(.30, .34, .16)),
                          pan=dict(h=1.25, kinds=['rush', 'rush', 'sedge_culm', 'sedge_culm'])),
}


class Layer:
    """Super-sampled drawing surface for one column: colour, alpha, normal."""

    def __init__(self, w, h):
        self.w, self.h = w * SS, h * SS
        self.col = Image.new('RGB', (self.w, self.h), (0, 0, 0))
        self.alp = Image.new('L', (self.w, self.h), 0)
        self.nrm = Image.new('RGB', (self.w, self.h), (128, 128, 255))
        self.dc, self.da, self.dn = ImageDraw.Draw(self.col), ImageDraw.Draw(self.alp), ImageDraw.Draw(self.nrm)

    def poly(self, pts, colour, normal, alpha=255):
        pts = [(x * SS, y * SS) for x, y in pts]
        self.dc.polygon(pts, fill=tuple(int(np.clip(c, 0, 1) * 255) for c in colour))
        self.da.polygon(pts, fill=alpha)
        n = np.asarray(normal, float); n = n / np.linalg.norm(n)
        self.dn.polygon(pts, fill=tuple(int((v * .5 + .5) * 255) for v in n))

    def ellipse(self, cx, cy, rx, ry, colour, normal=(0, 0, 1), alpha=255):
        box = [(cx - rx) * SS, (cy - ry) * SS, (cx + rx) * SS, (cy + ry) * SS]
        self.dc.ellipse(box, fill=tuple(int(np.clip(c, 0, 1) * 255) for c in colour))
        self.da.ellipse(box, fill=alpha)
        n = np.asarray(normal, float); n = n / np.linalg.norm(n)
        self.dn.ellipse(box, fill=tuple(int((v * .5 + .5) * 255) for v in n))

    def arrays(self):
        size = (self.w // SS, self.h // SS)
        c = np.asarray(self.col.resize(size, Image.LANCZOS)).astype(np.float32) / 255
        a = np.asarray(self.alp.resize(size, Image.LANCZOS)).astype(np.float32) / 255
        n = np.asarray(self.nrm.resize(size, Image.BILINEAR)).astype(np.float32) / 255 * 2 - 1
        return c, a, n


def lerp(a, b, t):
    return tuple(np.asarray(a) * (1 - t) + np.asarray(b) * t)


def blade(ly, rng, base, ang, L, w, arch, c_base, c_body, c_tip, tip_start, blunt=False, segs=14, fold=.45):
    """Draw one blade. base px (x,y image), ang = lean from vertical (rad, +right), L/w px."""
    pts, dirs = [], []
    p = np.array(base, float)
    side = 1 if ang >= 0 else -1
    for i in range(segs + 1):
        t = i / segs
        a = ang + side * arch * (math.pi / 2) * t ** 1.6
        d = np.array([math.sin(a), -math.cos(a)])
        pts.append(p.copy()); dirs.append(d)
        p = p + d * L / segs
    for i in range(segs):
        t0, t1 = i / segs, (i + 1) / segs
        wf = (lambda t: w * (1 - .25 * t)) if blunt else (lambda t: w * (0.85 + .15 * math.sin(math.pi * min(1, t * 2.5))) * (1 - t ** 2.2))
        w0, w1 = wf(t0), wf(t1)
        if not blunt and i == segs - 1:
            w1 = 0.0
        pa, pb = pts[i], pts[i + 1]
        na = np.array([-dirs[i][1], dirs[i][0]]); nb = np.array([-dirs[i + 1][1], dirs[i + 1][0]])
        tm = (t0 + t1) / 2
        col = lerp(c_base, c_body, min(1, tm * 3.0))
        if c_tip is not None and tm > tip_start:
            col = lerp(col, c_tip, min(1, (tm - tip_start) / max(1 - tip_start, 1e-3)) ** .8)
        jit = rng.uniform(.95, 1.05)
        col = tuple(np.clip(np.asarray(col) * jit, 0, 1))
        # V-fold: left half tilts one way, right half the other (perpendicular in GL space: image y flipped)
        nperp = np.array([na[0], -na[1]])
        for s, shade in ((-1, .93), (1, 1.0)):
            q = [pa, pb, pb + nb * s * w1 / 2, pa + na * s * w0 / 2]
            nrm = (nperp[0] * s * fold, nperp[1] * s * fold, 1.0)
            ly.poly([tuple(v) for v in q], tuple(np.asarray(col) * shade), nrm)
        # midrib highlight
        if w0 > 3:
            q = [pa - na * .6, pb - nb * .6, pb + nb * .6, pa + na * .6]
            ly.poly([tuple(v) for v in q], tuple(np.clip(np.asarray(col) * 1.12, 0, 1)), (0, 0, 1))
    return pts[-1], dirs[-1]


def draw_tuft(spec, rng, Wpx, Hpx):
    ly = Layer(Wpx, Hpx)
    ppm = Hpx / spec['h']
    n = int(rng.integers(*spec['n']))
    order = []
    for k in range(n):
        dry = rng.random() < spec['dry']
        cols = spec.get('dry_cols', DRY) if dry else spec['cols']
        c_body = cols[int(rng.integers(len(cols)))]
        c_body = tuple(np.clip(np.asarray(c_body) * rng.uniform(.88, 1.1), 0, 1))
        tip = spec['tip']
        c_tip = tip[0][int(rng.integers(len(tip[0])))] if tip and rng.random() < tip[1] + .3 else None
        L = rng.uniform(*spec['L']) * ppm
        ang = rng.normal(0, math.radians(spec['spread']))
        ang = ang * (1 + .6 * (1 - L / (spec['L'][1] * ppm)))  # shorter blades lean out more
        bx = Wpx / 2 + rng.normal(0, Wpx * spec['base'] * .25)
        order.append((L, dry, bx, ang, c_body, c_tip))
    order.sort(key=lambda o: -o[0] * (0.5 + rng.random()))  # long blades first (behind)
    for L, dry, bx, ang, c_body, c_tip in order:
        w = rng.uniform(*spec['w']) * ppm * (.8 if dry else 1)
        arch = rng.uniform(*spec['arch'])
        base_col = tuple(np.asarray(spec['base_col']) * rng.uniform(.8, 1.1))
        blade(ly, rng, (bx, Hpx - 1), ang, L, max(w, 1.2), arch, base_col, c_body, c_tip, rng.uniform(.45, .8),
              blunt=rng.random() < spec['blunt'])
    return ly


# ---------------------------------------------------------------------------
# culms + heads
# ---------------------------------------------------------------------------
_photo_heads = {}


def photo_heads(aid):
    if aid not in _photo_heads:
        _photo_heads[aid] = vt.extract_sprites(aid, min_area=25000)
    return _photo_heads[aid]


def culm(ly, rng, base, height, lean, col, w=2.0, segs=10, nod=0.):
    pts = []
    p = np.array(base, float)
    for i in range(segs + 1):
        t = i / segs
        a = lean + nod * t ** 3
        pts.append(p.copy())
        p = p + np.array([math.sin(a), -math.cos(a)]) * height / segs
    for i in range(segs):
        pa, pb = np.array(pts[i]), np.array(pts[i + 1])
        d = (pb - pa) / max(np.linalg.norm(pb - pa), 1e-6); nn = np.array([-d[1], d[0]])
        ww = w * (1 - .4 * i / segs)
        ly.poly([tuple(pa - nn * ww / 2), tuple(pb - nn * ww / 2), tuple(pb + nn * ww / 2), tuple(pa + nn * ww / 2)],
                col, (0, 0, 1))
    return np.array(pts[-1]), (np.array(pts[-1]) - np.array(pts[-2]))


def spikelets_along(ly, rng, p0, d, length, n, size, col, spread=0.0, droop=0.0):
    d = d / np.linalg.norm(d)
    for k in range(n):
        t = k / max(n - 1, 1)
        p = p0 + d * length * t
        off = np.array([-d[1], d[0]]) * rng.normal(0, spread)
        c = tuple(np.clip(np.asarray(col) * rng.uniform(.8, 1.15), 0, 1))
        ly.ellipse(p[0] + off[0], p[1] + off[1] + droop * t, size * rng.uniform(.6, 1.0), size * 1.8 * rng.uniform(.7, 1.0), c,
                   (rng.normal(0, .3), rng.normal(0, .3), 1))


def draw_heads(kind, h, rng, Wpx, Hpx):
    ly = Layer(Wpx, Hpx)
    ppm = Hpx / h
    stems = {'meadow_heads': 13, 'flowers': 7, 'turkeyfoot': 14, 'switchgrass': 13, 'themeda': 10, 'savanna_panicle': 9,
             'arid_panicle': 7, 'alpine_spike': 10, 'cottongrass': 8, 'sedge_spike': 9, 'rush': 14, 'sedge_culm': 9}[kind]
    for k in range(stems):
        bx = Wpx / 2 + rng.normal(0, Wpx * .07)
        lean = rng.normal(0, math.radians(7 if kind not in ('flowers',) else 10))
        H = Hpx * rng.uniform(.62, .97)
        if kind == 'meadow_heads':
            top, d = culm(ly, rng, (bx, Hpx - 1), H * .85, lean, (.42, .48, .22), w=1.6 * ppm / 600, nod=rng.uniform(-.3, .3))
            if rng.random() < .55:  # timothy-like dense spike
                spikelets_along(ly, rng, top, d, .07 * ppm, 26, .0016 * ppm, (.55, .55, .32), spread=.0012 * ppm)
            else:  # photo seed head (ambientCG Foliage002/003)
                spr = photo_heads('Foliage002' if rng.random() < .5 else 'Foliage003')
                s = spr[int(rng.integers(len(spr)))]
                cv = vt.Canvas(Wpx, Hpx)
                cv.paste(s, (top[0], top[1] + .02 * ppm), .20 * ppm, math.atan2(-d[1], d[0]), flip=rng.random() < .5,
                         tint=(.9, .85, .65))
                _blit_canvas(ly, cv)
        elif kind == 'flowers':
            top, d = culm(ly, rng, (bx, Hpx - 1), H * rng.uniform(.5, .8), lean, (.30, .42, .14), w=1.8 * ppm / 600, nod=rng.uniform(-.2, .2))
            # a couple of small leaves on the stem
            for j in range(2):
                y = Hpx - 1 - H * rng.uniform(.1, .4) * .7
                blade(ly, rng, (bx, y), rng.choice([-1, 1]) * rng.uniform(.6, 1.1), .05 * ppm, .008 * ppm, .3,
                      (.25, .38, .12), (.28, .42, .14), None, 1.0, segs=6, fold=.3)
            petal = [(.95, .95, .92), (.95, .82, .15), (.62, .40, .78), (.95, .95, .92), (.85, .25, .30)][int(rng.integers(5))]
            r = rng.uniform(.008, .016) * ppm
            for pk in range(10):
                a = pk / 10 * 2 * math.pi
                ly.ellipse(top[0] + math.cos(a) * r * .7, top[1] + math.sin(a) * r * .35, r * .45, r * .22, petal, (math.cos(a) * .3, -math.sin(a) * .3, 1))
            ly.ellipse(top[0], top[1], r * .35, r * .25, (.85, .65, .10) if petal[2] > .5 else (.55, .40, .10))
        elif kind == 'turkeyfoot':  # big bluestem: 2-4 purple-bronze racemes at the top
            col_stem = lerp((.42, .44, .30), (.55, .32, .25), rng.random())
            top, d = culm(ly, rng, (bx, Hpx - 1), H, lean, col_stem, w=2.6 * ppm / 1100, nod=rng.uniform(-.15, .15))
            for r in range(int(rng.integers(2, 5))):
                a = math.atan2(d[1], d[0]) + rng.uniform(-.45, .45)
                dd = np.array([math.cos(a), math.sin(a)])
                spikelets_along(ly, rng, top, dd, rng.uniform(.06, .10) * ppm, 14, .0014 * ppm,
                                BRONZE[int(rng.integers(len(BRONZE)))], spread=.0006 * ppm)
        elif kind == 'switchgrass':  # open, airy diffuse panicle
            col_stem = lerp((.40, .44, .30), (.55, .40, .26), rng.random())
            top, d = culm(ly, rng, (bx, Hpx - 1), H * .78, lean, col_stem, w=2.4 * ppm / 1100)
            plen = rng.uniform(.25, .40) * ppm
            for b in range(int(rng.integers(8, 13))):
                t = b / 12
                p0 = top + d / np.linalg.norm(d) * plen * t
                side = 1 if b % 2 else -1
                a = math.atan2(d[1], d[0]) + side * rng.uniform(.35, .8)
                dd = np.array([math.cos(a), math.sin(a)])
                bl = plen * (1 - t) * rng.uniform(.4, .7)
                q = p0 + dd * bl
                ly.poly([tuple(p0), tuple(q), tuple(q + np.array([1, 0])), tuple(p0 + np.array([1, 0]))], col_stem, (0, 0, 1))
                for s in range(6):
                    pp = p0 + dd * bl * (s + 1) / 6
                    ly.ellipse(pp[0], pp[1], .0012 * ppm, .0022 * ppm, lerp((.55, .40, .30), (.70, .55, .35), rng.random()))
            top2 = top + d / np.linalg.norm(d) * plen
        elif kind in ('themeda', 'savanna_panicle', 'arid_panicle'):
            stem_col = (.70, .58, .34) if kind != 'arid_panicle' else (.78, .72, .54)
            top, d = culm(ly, rng, (bx, Hpx - 1), H * .85, lean, stem_col, w=1.6 * ppm / 900, nod=rng.uniform(-.4, .4))
            if kind == 'themeda':  # red-oat grass: drooping clusters of reddish spikelets
                for c in range(int(rng.integers(2, 4))):
                    p0 = top - d * rng.uniform(0, 1.5)
                    spikelets_along(ly, rng, p0, np.array([rng.normal(0, .5), 1.0]), .03 * ppm, 5, .0018 * ppm, (.72, .44, .26), spread=.002 * ppm)
            else:
                plen = rng.uniform(.10, .18) * ppm
                spikelets_along(ly, rng, top, d, plen, 22, .0012 * ppm, (.80, .70, .48) if kind == 'savanna_panicle' else (.86, .80, .64),
                                spread=.006 * ppm if kind == 'savanna_panicle' else .002 * ppm)
        elif kind == 'alpine_spike':
            top, d = culm(ly, rng, (bx, Hpx - 1), H * .9, lean, (.45, .42, .26), w=1.2 * ppm / 900)
            spikelets_along(ly, rng, top, d, .025 * ppm, 10, .0018 * ppm, (.40, .30, .28), spread=.0015 * ppm)
        elif kind == 'cottongrass':  # Eriophorum: white cotton tufts
            top, d = culm(ly, rng, (bx, Hpx - 1), H * .85, lean, (.40, .40, .20), w=1.4 * ppm / 900)
            for f in range(24):
                a = rng.uniform(0, 2 * math.pi); rr = rng.uniform(0, .008) * ppm
                ly.ellipse(top[0] + math.cos(a) * rr, top[1] - .006 * ppm + math.sin(a) * rr * 1.2, .0018 * ppm, .0026 * ppm,
                           (.95, .94, .90), (math.cos(a) * .5, -math.sin(a) * .5, 1), alpha=200)
        elif kind == 'sedge_spike':
            top, d = culm(ly, rng, (bx, Hpx - 1), H * .8, lean, (.38, .36, .18), w=1.4 * ppm / 900)
            spikelets_along(ly, rng, top, d, .012 * ppm, 6, .0022 * ppm, (.28, .20, .14), spread=.001 * ppm)
        elif kind == 'rush':  # Juncus: round dark green stems, brown cluster just below the tip
            top, d = culm(ly, rng, (bx, Hpx - 1), H, lean, (.20, .32, .12), w=2.6 * ppm / 1100)
            p0 = np.array([bx, Hpx - 1]) + (top - np.array([bx, Hpx - 1])) * rng.uniform(.72, .85)
            for f in range(9):
                ly.ellipse(p0[0] + rng.normal(0, .004 * ppm) + .004 * ppm, p0[1] + rng.normal(0, .008 * ppm), .002 * ppm, .003 * ppm, (.42, .30, .16))
        elif kind == 'sedge_culm':  # Carex: triangular culm, dark brown spikes at the top
            top, d = culm(ly, rng, (bx, Hpx - 1), H * .95, lean, (.30, .40, .16), w=3.0 * ppm / 1100, nod=rng.uniform(-.2, .2))
            for s in range(int(rng.integers(2, 4))):
                p0 = top - d / np.linalg.norm(d) * s * .05 * ppm
                spikelets_along(ly, rng, p0, d + np.array([rng.normal(0, .3), 0]), .04 * ppm, 10, .0022 * ppm, (.25, .18, .10), spread=.001 * ppm)
    return ly


def _blit_canvas(ly, cv):
    """Composite a vt.Canvas (photo sprite) onto a Layer (super-sampled)."""
    a = Image.fromarray((np.clip(cv.a, 0, 1) * 255).astype(np.uint8), 'L').resize((ly.w, ly.h), Image.BILINEAR)
    c = Image.fromarray((np.clip(cv.rgb, 0, 1) * 255).astype(np.uint8), 'RGB').resize((ly.w, ly.h), Image.BILINEAR)
    n = Image.fromarray(((np.clip(cv.n, -1, 1) * .5 + .5) * 255).astype(np.uint8), 'RGB').resize((ly.w, ly.h), Image.BILINEAR)
    ly.col.paste(c, (0, 0), a); ly.nrm.paste(n, (0, 0), a)
    ly.alp.paste(Image.fromarray(np.maximum(np.asarray(ly.alp), np.asarray(a))))
    ly.dc, ly.da, ly.dn = ImageDraw.Draw(ly.col), ImageDraw.Draw(ly.alp), ImageDraw.Draw(ly.nrm)


def detail_noise(shape, rng):
    h, w = shape
    n = vt.fbm((h, w), rng, 5, 4, aspect=(8, 1))
    fine = rng.random((h, w)).astype(np.float32)
    from scipy import ndimage
    fine = ndimage.gaussian_filter(fine, (2.5, .5))
    return (.88 + .18 * n + .12 * (fine - .5))[..., None]


def build_atlas(name, layers, rng, sources, params):
    cols = [ly.arrays() for ly in layers]
    rgb = np.concatenate([c[0] for c in cols], 1); a = np.concatenate([c[1] for c in cols], 1); n = np.concatenate([c[2] for c in cols], 1)
    rgb = np.clip(rgb * detail_noise(a.shape, rng), 0, 1)
    rgb = vt.edge_pad(rgb, a)
    stem = f'T_{name}'
    p = OUT / f'{stem}_BaseColor.png'
    vt.save_rgba(p, rgb, a)
    files = [p] + vt.save_normals(stem, n)
    return {'name': stem, 'kind': 'grass_card_atlas', 'files': [{'path': Path(f).relative_to(ROOT).as_posix(), 'sha256': vt.sha(f)} for f in files],
            'derived_from': sources, 'license': 'CC0-1.0 (generated' + (', derived from CC0 inputs)' if sources else ')'),
            'generator': GENERATOR, 'params': params, 'coverage': round(float(a.mean()), 3)}


def main():
    recs = []
    for ti, (t, cfg) in enumerate(TYPES.items()):
        rng = np.random.default_rng(5000 + ti)
        W, H = 512, cfg['H']
        layers = [draw_tuft(cfg['leaf'], rng, W, H) for _ in range(4)]
        lp = {k: v for k, v in cfg['leaf'].items() if k not in ('cols', 'dry_cols', 'tip', 'base_col')}
        lp.update(column_px=[W, H], columns=4, card_m=[cfg['leaf']['h'] * W / H, cfg['leaf']['h']], seed=5000 + ti,
                  layout='column i spans u in [i/4,(i+1)/4]; tuft base at bottom centre (v=0)')
        recs.append(build_atlas(f'grass_{t}_Leaf', layers, rng, [], lp))
        if cfg['pan']:
            pc = cfg['pan']
            layers = [draw_heads(k, pc['h'], rng, W, H) for k in pc['kinds']]
            src = ['ambientcg:Foliage002', 'ambientcg:Foliage003'] if 'meadow_heads' in pc['kinds'] else []
            recs.append(build_atlas(f'grass_{t}_Panicle', layers, rng, src,
                                    {'kinds': pc['kinds'], 'column_px': [W, H], 'card_m': [pc['h'] * W / H, pc['h']], 'seed': 5000 + ti}))
        print(t, [r['coverage'] for r in recs[-2:]], flush=True)
    man_p = OUT / 'textures_v1.json'
    man = json.loads(man_p.read_text(encoding='utf-8'))
    new = {r['name']: r for r in recs}
    man['textures'] = [new.pop(t['name'], t) for t in man['textures'] if t['name'] != 'T_grass_tundra_sedge_Moss'] + list(new.values())
    man['updated_utc'] = datetime.now(timezone.utc).isoformat()
    man_p.write_text(json.dumps(man, indent=2), encoding='utf-8')
    print('grass textures:', len(recs))


if __name__ == '__main__':
    main()
