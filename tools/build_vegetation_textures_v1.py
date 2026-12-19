"""Build derived textures for procedural vegetation v1 from the CC0 sources.

Inputs : data/assets/vegetation_procedural_v1/_sources/* (tools/fetch_vegetation_textures_v1.py)
Outputs: data/assets/vegetation_procedural_v1/textures/T_*.png|jpg + textures_v1.json

Derived products (all deterministic, seeded):
  * leaf cluster cards (twig + photo leaves cut from ambientCG LeafSet atlases),
    RGBA base colour (alpha = mask, colour edge-padded), normal GL + DX
  * palm frond cards (pinnae cut from ambientCG Foliage001 blades)
  * blade strip atlases (corn / reed / rice leaves, from Foliage001)
  * seed-head atlases (reed plume / rice panicle, from Foliage002)
  * wheat ear atlas, cattail spike, birch bark (procedural, numpy only)
  * hay bale side (ambientCG ThatchedRoof001A) + photo end (Poly Haven reed_roof_04 + polar straw), recoloured
  * bark sets copied from Poly Haven (albedo / normal GL+DX / roughness)
Normal maps: *_Normal_GL (Blender) and *_Normal_DX (Unreal) are written for every set.

Usage: .venv\\Scripts\\python.exe tools\\build_vegetation_textures_v1.py
"""
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/assets/vegetation_procedural_v1'
SRC = BASE / '_sources'
OUT = BASE / 'textures'
GENERATOR = 'tools/build_vegetation_textures_v1.py'
records = []


def src_dir(aid):
    hits = list(SRC.glob(f'*_{aid}'))
    assert len(hits) == 1, aid
    return hits[0]


def load(aid, m, mode=None):
    im = Image.open(src_dir(aid) / f'{m}_2k.jpg')
    return np.asarray(im.convert(mode) if mode else im).astype(np.float32) / 255.0


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def record(name, files, sources, params, kind):
    records.append({'name': name, 'kind': kind, 'files': [{'path': Path(f).relative_to(ROOT).as_posix(), 'sha256': sha(f)} for f in files],
                    'derived_from': sources, 'license': 'CC0-1.0 (derived from CC0 inputs)' if sources else 'CC0-1.0 (generated)',
                    'generator': GENERATOR, 'params': params})


def save_rgba(path, rgb, a):
    arr = np.dstack([np.clip(rgb, 0, 1), np.clip(a, 0, 1)])
    Image.fromarray((arr * 255 + .5).astype(np.uint8), 'RGBA').save(path, optimize=True)


def save_rgb(path, rgb, quality=None):
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255 + .5).astype(np.uint8), 'RGB')
    img.save(path, quality=quality) if quality else img.save(path, optimize=True)


def save_normals(stem, n):
    """n: HxWx3 unit vectors, +Y = image up (OpenGL). Writes GL and DX."""
    n = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
    gl = n * .5 + .5
    dx = gl.copy(); dx[..., 1] = 1 - dx[..., 1]
    p1, p2 = OUT / f'{stem}_Normal_GL.png', OUT / f'{stem}_Normal_DX.png'
    save_rgb(p1, gl); save_rgb(p2, dx)
    return [p1, p2]


def edge_pad(rgb, a):
    """Fill transparent texels with nearby leaf colour so mips do not halo."""
    out = rgb.copy()
    w = a[..., None]
    filled = np.zeros_like(a)
    for sigma in (3, 10, 30, 90):
        num = ndimage.gaussian_filter(rgb * w, (sigma, sigma, 0))
        den = ndimage.gaussian_filter(a, sigma)[..., None]
        est = num / np.maximum(den, 1e-6)
        m = (den[..., 0] > 1e-3) & (filled < .5) & (a < .5)
        out[m] = est[m]; filled[m] = 1
    rest = (filled < .5) & (a < .5)
    if rest.any():
        out[rest] = (rgb * w).sum((0, 1)) / max(a.sum(), 1e-6)
    return np.where(w > .5, rgb, out)


def height_to_normal(h, strength):
    gy, gx = np.gradient(h)
    n = np.dstack([-gx * strength, gy * strength, np.ones_like(h)])  # image y down -> GL y up
    return n / np.linalg.norm(n, axis=2, keepdims=True)


def fbm(shape, rng, octaves=5, base=8, aspect=(1, 1)):
    h, w = shape
    acc = np.zeros(shape, np.float32); amp = 1.0; tot = 0
    for o in range(octaves):
        gh, gw = max(2, int(base * aspect[0] * 2 ** o)), max(2, int(base * aspect[1] * 2 ** o))
        g = rng.random((gh, gw)).astype(np.float32)
        up = np.asarray(Image.fromarray(g).resize((w, h), Image.BICUBIC))
        acc += up * amp; tot += amp; amp *= .5
    return acc / tot


# ---------------------------------------------------------------------------
# sprite extraction (leaves / blades / heads) from an ambientCG atlas
# ---------------------------------------------------------------------------
class Sprite:
    def __init__(self, rgb, a, n):
        self.rgb, self.a, self.n = rgb, a, n  # aligned: long axis vertical, base at bottom row
        self.h, self.w = a.shape


def rotate_vec(n, ang):
    c, s = math.cos(ang), math.sin(ang)
    x, y = n[..., 0].copy(), n[..., 1].copy()
    n[..., 0] = x * c - y * s
    n[..., 1] = x * s + y * c
    return n


def pil_rot(arr, deg, resample=Image.BICUBIC):
    chans = [arr] if arr.ndim == 2 else [arr[..., i] for i in range(arr.shape[2])]
    out = [np.asarray(Image.fromarray(c.astype(np.float32), 'F').rotate(deg, resample=resample, expand=True)) for c in chans]
    return out[0] if arr.ndim == 2 else np.dstack(out)


def extract_sprites(aid, min_area=4000, max_rel_area=1.8, exclude_largest=False):
    rgb = load(aid, 'albedo', 'RGB'); a = load(aid, 'opacity', 'L'); n = load(aid, 'normal_gl', 'RGB') * 2 - 1
    lab, cnt = ndimage.label(a > .5)
    areas = ndimage.sum(np.ones_like(a), lab, range(1, cnt + 1))
    keep = [i + 1 for i, s in enumerate(areas) if s >= min_area]
    med = np.median([areas[i - 1] for i in keep])
    keep = [i for i in keep if areas[i - 1] <= max_rel_area * med]
    sprites = []
    grown = ndimage.grey_dilation(lab, size=(7, 7))
    for i in keep:
        ys, xs = np.nonzero(lab == i)
        y0, y1, x0, x1 = ys.min() - 6, ys.max() + 7, xs.min() - 6, xs.max() + 7
        y0, x0 = max(y0, 0), max(x0, 0)
        mask = ((grown[y0:y1, x0:x1] == i) | (lab[y0:y1, x0:x1] == i)).astype(np.float32)
        ca = a[y0:y1, x0:x1] * mask
        crgb, cn = rgb[y0:y1, x0:x1].copy(), n[y0:y1, x0:x1].copy()
        # principal axis (image coords, y down)
        yy, xx = np.nonzero(ca > .5)
        cov = np.cov(np.vstack([xx - xx.mean(), yy - yy.mean()]))
        ev, evec = np.linalg.eigh(cov)
        vx, vy = evec[:, 1]
        if vy < 0:  # make the axis point "down" (towards base guess = lower end in atlas)
            vx, vy = -vx, -vy
        # angle (y-up frame) of the base->tip direction = -(vx, vy) in image -> (−vx, +vy) in y-up
        tip_dir = np.array([-vx, vy])
        ang_now = math.atan2(tip_dir[1], tip_dir[0])
        rot = math.pi / 2 - ang_now  # rotate CCW so tip points up
        deg = math.degrees(rot)
        ra = pil_rot(ca, deg); rrgb = pil_rot(crgb, deg); rn = rotate_vec(pil_rot(cn, deg), rot)
        yy, xx = np.nonzero(ra > .3)
        if len(yy) < 50:
            continue
        sl = (slice(yy.min(), yy.max() + 1), slice(xx.min(), xx.max() + 1))
        sprites.append(Sprite(rrgb[sl], np.clip(ra[sl], 0, 1), rn[sl]))
    assert sprites, aid
    return sprites


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.rgb = np.zeros((h, w, 3), np.float32)
        self.a = np.zeros((h, w), np.float32)
        self.n = np.zeros((h, w, 3), np.float32); self.n[..., 2] = 1

    def paste(self, sp, base_xy, length_px, ang, width_px=None, flip=False, tint=(1, 1, 1)):
        """Place sprite with its base at base_xy (pixels, y down), tip direction = ang (rad, y-up frame, 0 = +x)."""
        sx = (width_px / sp.w) if width_px else length_px / sp.h
        sy = length_px / sp.h
        nw, nh = max(2, int(sp.w * sx)), max(2, int(sp.h * sy))
        rs = lambda c: np.asarray(Image.fromarray(c.astype(np.float32), 'F').resize((nw, nh), Image.BILINEAR))
        a = rs(sp.a); rgb = np.dstack([rs(sp.rgb[..., i]) for i in range(3)]); n = np.dstack([rs(sp.n[..., i]) for i in range(3)])
        if width_px:  # non-uniform scale: adjust normals (x scaled by 1/sx relative)
            n[..., 0] *= (sy / sx)
        if flip:
            a, rgb, n = a[:, ::-1], rgb[:, ::-1], n[:, ::-1].copy(); n[..., 0] *= -1
        # pad so that the base (bottom centre) is the image centre
        L = int(math.hypot(nw, nh)) + 4
        pa = np.zeros((2 * L, 2 * L), np.float32); prgb = np.zeros((2 * L, 2 * L, 3), np.float32); pn = np.zeros((2 * L, 2 * L, 3), np.float32); pn[..., 2] = 1
        x0 = L - nw // 2; y0 = L - nh
        pa[y0:y0 + nh, x0:x0 + nw] = a; prgb[y0:y0 + nh, x0:x0 + nw] = rgb; pn[y0:y0 + nh, x0:x0 + nw] = n
        rot = ang - math.pi / 2
        deg = math.degrees(rot)
        pa = pil_rot(pa, deg); prgb = pil_rot(prgb, deg); pn = rotate_vec(pil_rot(pn, deg), rot)
        cy, cx = pa.shape[0] // 2, pa.shape[1] // 2
        bx, by = int(round(base_xy[0])), int(round(base_xy[1]))
        X0, Y0 = bx - cx, by - cy
        xs0, ys0 = max(0, -X0), max(0, -Y0)
        xs1, ys1 = min(pa.shape[1], self.w - X0), min(pa.shape[0], self.h - Y0)
        if xs1 <= xs0 or ys1 <= ys0:
            return
        sa = np.clip(pa[ys0:ys1, xs0:xs1], 0, 1)[..., None]
        dst = (slice(Y0 + ys0, Y0 + ys1), slice(X0 + xs0, X0 + xs1))
        self.rgb[dst] = prgb[ys0:ys1, xs0:xs1] * np.array(tint, np.float32) * sa + self.rgb[dst] * (1 - sa)
        self.n[dst] = pn[ys0:ys1, xs0:xs1] * sa + self.n[dst] * (1 - sa)
        self.a[dst] = sa[..., 0] + self.a[dst] * (1 - sa[..., 0])

    def line(self, pts, widths, color):
        """Draw a tapered stroke (twig) as alpha + colour + rounded normal."""
        img = Image.new('L', (self.w, self.h), 0); d = ImageDraw.Draw(img)
        for (p, q), w in zip(zip(pts[:-1], pts[1:]), widths):
            d.line([tuple(p), tuple(q)], fill=255, width=max(1, int(w)))
            r = max(1, int(w)) / 2
            d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=255)
        m = np.asarray(img).astype(np.float32) / 255
        dist = ndimage.distance_transform_edt(m > .5)
        g = ndimage.gaussian_filter(dist, 1.0)
        gy, gx = np.gradient(g)
        nn = np.dstack([-gx * 1.5, gy * 1.5, np.ones_like(g)])
        nn /= np.linalg.norm(nn, axis=2, keepdims=True)
        sa = m[..., None]
        self.rgb = np.array(color, np.float32) * (0.8 + 0.2 * np.clip(dist / 3, 0, 1))[..., None] * sa + self.rgb * (1 - sa)
        self.n = nn * sa + self.n * (1 - sa)
        self.a = m + self.a * (1 - m)


def tint_rgb(rgb, mul=(1, 1, 1), sat=1.0, gain=1.0, add=(0, 0, 0)):
    lum = (rgb * np.array([.2126, .7152, .0722])).sum(-1, keepdims=True)
    out = lum + (rgb - lum) * sat
    return np.clip(out * np.array(mul) * gain + np.array(add), 0, 1)


# ---------------------------------------------------------------------------
# leaf cluster cards
# ---------------------------------------------------------------------------
LEAF_CARDS = {
    # species: atlas, leaf length m, card size m, leaves per card, twig colour, tint, leaf angle deg range, twig style
    'birch':    dict(atlas='LeafSet024', leaf=0.055, card=0.50, count=72, twig=(.30, .17, .12), tint=dict(sat=1.15, gain=.85), ang=(35, 75), style='weeping'),
    'oak':      dict(atlas='LeafSet016', leaf=0.10, card=0.60, count=48, twig=(.33, .26, .19), tint=dict(sat=.95, gain=.82, mul=(.92, 1, .85)), ang=(30, 80), style='tufted'),
    'apple':    dict(atlas='LeafSet005', leaf=0.075, card=0.50, count=54, twig=(.30, .22, .17), tint=dict(sat=1.05, gain=1.15), ang=(35, 70), style='spur'),
    'acacia':   dict(atlas='LeafSet002', leaf=0.05, card=0.45, count=100, twig=(.26, .20, .16), tint=dict(sat=.95, gain=.72, mul=(.95, 1.0, .75)), ang=(40, 85), style='zigzag'),
    'olive':    dict(atlas='LeafSet013', leaf=0.065, card=0.45, count=80, twig=(.40, .38, .32), tint=dict(sat=.45, gain=1.0, mul=(.95, 1.0, .92), add=(.05, .06, .05)), ang=(25, 55), style='straight'),
    'mangrove': dict(atlas='LeafSet022', leaf=0.11, card=0.55, count=40, twig=(.30, .24, .18), tint=dict(sat=1.1, gain=.75, mul=(.85, 1.0, .85)), ang=(30, 70), style='tufted'),
    'grape':    dict(atlas='LeafSet029', leaf=0.15, card=0.60, count=16, twig=(.40, .33, .20), tint=dict(sat=1.0, gain=.9, mul=(1.0, 1.0, .85)), ang=(40, 80), style='cane'),
}


def twig_paths(style, rng, W, H):
    """Return list of twigs: (points px, widths px). Base of main twig at bottom centre."""
    twigs = []
    bx, by = W / 2, H - 1
    n = 14
    lean = rng.uniform(-.08, .08)
    if style == 'weeping':
        main = [(bx + W * (lean * t + .10 * math.sin(t * 2.4)), by - H * .92 * t) for t in np.linspace(0, 1, n)]
    elif style == 'zigzag':
        main = [(bx + W * (lean * t + (.03 if i % 2 else -.03)), by - H * .9 * t) for i, t in enumerate(np.linspace(0, 1, n))]
    else:
        main = [(bx + W * (lean * t + .04 * math.sin(t * 3.1)), by - H * .88 * t) for t in np.linspace(0, 1, n)]
    twigs.append((main, list(np.linspace(9, 3, n - 1) * W / 1024)))
    nside = {'weeping': 6, 'tufted': 5, 'spur': 6, 'zigzag': 6, 'straight': 5, 'cane': 2}[style]
    for k in range(nside):
        t0 = rng.uniform(.18, .65)
        i0 = int(t0 * (n - 1))
        sx, sy = main[i0]
        side = 1 if k % 2 == 0 else -1
        ang = math.radians(90 - side * rng.uniform(30, 60))  # y-up frame
        ln = H * rng.uniform(.25, .42) * (1 - t0 * .4)
        pts = []
        for t in np.linspace(0, 1, 8):
            droop = (t * t * .25 * ln) if style == 'weeping' else 0
            pts.append((sx + math.cos(ang) * ln * t, sy - math.sin(ang) * ln * t + droop))
        twigs.append((pts, list(np.linspace(6, 2, 7) * W / 1024)))
    return twigs


def build_leaf_card(sp, cfg, size=1024, seed=0):
    rng = np.random.default_rng(seed)
    sprites = extract_sprites(cfg['atlas'])
    W = H = size
    px_per_m = size / cfg['card']
    cv = Canvas(W, H)
    twigs = twig_paths(cfg['style'], rng, W, H)
    for pts, widths in twigs:
        cv.line([(x, y) for x, y in pts], widths, cfg['twig'])
    # leaf attach points along twigs (skip bottom 15 % of main twig)
    attach = []
    for ti, (pts, _) in enumerate(twigs):
        pts = np.array(pts)
        seg = np.diff(pts, axis=0); seglen = np.linalg.norm(seg, axis=1); cum = np.concatenate([[0], np.cumsum(seglen)])
        for s in np.linspace(.15 if ti == 0 else .1, 1.0, 40):
            d = s * cum[-1]; j = min(np.searchsorted(cum, d) - 1, len(seg) - 1); j = max(j, 0)
            p = pts[j] + seg[j] * ((d - cum[j]) / max(seglen[j], 1e-6))
            direction = math.atan2(-seg[j][1], seg[j][0])
            attach.append((p, direction, s, ti))
    rng.shuffle(attach)
    if cfg['style'] in ('tufted',):  # cluster leaves near twig tips
        attach.sort(key=lambda t: -t[2] + rng.uniform(0, .5))
    chosen = attach[:cfg['count']]
    chosen.sort(key=lambda t: t[2])
    for k, (p, direction, s, ti) in enumerate(chosen):
        spr = sprites[rng.integers(len(sprites))]
        side = 1 if rng.random() < .5 else -1
        if s > .96:
            a = direction + rng.uniform(-.2, .2)
        else:
            a = direction + side * math.radians(rng.uniform(*cfg['ang']))
        length = cfg['leaf'] * rng.uniform(.8, 1.15) * px_per_m * (1 - .25 * (s > .9))
        tint = rng.uniform(.88, 1.08)
        hue = (tint, tint * rng.uniform(.97, 1.03), tint * rng.uniform(.9, 1.05))
        cv.paste(spr, p, length, a, flip=rng.random() < .5, tint=hue)
    rgb = tint_rgb(cv.rgb, **cfg['tint'])
    rgb = edge_pad(rgb, cv.a)
    stem = f'T_{sp}_LeafCard'
    p_col = OUT / f'{stem}_BaseColor.png'
    save_rgba(p_col, rgb, cv.a)
    files = [p_col] + save_normals(stem, cv.n)
    record(stem, files, [f"ambientcg:{cfg['atlas']}"], {k: v for k, v in cfg.items() if k != 'tint'} | {'size_px': size, 'seed': seed,
           'card_m': cfg['card'], 'card_origin': 'twig base at bottom centre (u=0.5, v=0)'}, 'leaf_cluster_card')
    return float(cv.a.mean())


# ---------------------------------------------------------------------------
# palm fronds
# ---------------------------------------------------------------------------
def build_palm_frond(name, width_m, length_m, pinna_len, pinna_w, angle_deg, tint, seed, size=(512, 2048), stiff=False):
    rng = np.random.default_rng(seed)
    blades = extract_sprites('Foliage001', min_area=20000)
    W, H = size
    ppm = H / length_m
    assert abs(W / width_m - ppm) / ppm < .05, 'frond texels must be square'
    cv = Canvas(W, H)
    # rachis: v=0 (bottom) = frond base, top = tip
    pts = [(W / 2, H - 1 - t * (H - 2)) for t in np.linspace(0, 1, 30)]
    widths = list(np.linspace(.035, .006, 29) * ppm)
    spacing = pinna_w * (1.05 if not stiff else 1.6)
    s = .06
    pinnae = []
    while s < .985:
        for side in (-1, 1):
            t = s + rng.uniform(-.003, .003)
            env = math.sin(math.pi * min(1, (t - .02) / .98) ** .8) ** .6  # longest mid-frond
            ln = pinna_len * (0.25 + .75 * env) * rng.uniform(.9, 1.1)
            ang = math.radians(90 - side * (angle_deg + rng.uniform(-6, 6)))
            pinnae.append((t, side, ln, ang))
        s += spacing / length_m
    for t, side, ln, ang in pinnae:
        bx, by = W / 2 + side * widths[min(28, int(t * 29))] * .3, H - 1 - t * (H - 2)
        spr = blades[rng.integers(len(blades))]
        tt = rng.uniform(.88, 1.06)
        cv.paste(spr, (bx, by), ln * ppm, ang, width_px=pinna_w * ppm * rng.uniform(.85, 1.15), flip=rng.random() < .5,
                 tint=(tt, tt, tt))
    cv.line(pts, widths, (.62, .60, .36))
    rgb = tint_rgb(cv.rgb, **tint)
    rgb = edge_pad(rgb, cv.a)
    stem = f'T_{name}'
    p = OUT / f'{stem}_BaseColor.png'
    save_rgba(p, rgb, cv.a)
    record(stem, [p] + save_normals(stem, cv.n), ['ambientcg:Foliage001'],
           {'width_m': width_m, 'length_m': length_m, 'pinna_len_m': pinna_len, 'pinna_width_m': pinna_w, 'angle_deg': angle_deg,
            'seed': seed, 'layout': 'rachis along V at u=0.5; v=0 frond base, v=1 tip'}, 'palm_frond_card')


# ---------------------------------------------------------------------------
# blade strip + seed head atlases (4 columns)
# ---------------------------------------------------------------------------
def build_column_atlas(name, aid, tint, seed, size=(1024, 2048), min_area=20000, fill_w=.9):
    rng = np.random.default_rng(seed)
    spr = extract_sprites(aid, min_area=min_area)
    spr.sort(key=lambda s: -s.h)
    W, H = size
    cv = Canvas(W, H)
    cw = W // 4
    for c in range(4):
        s = spr[c % len(spr)]
        cv.paste(s, (c * cw + cw / 2, H - 2), H * .985, math.pi / 2, width_px=cw * fill_w if fill_w else None, flip=bool(c % 2))
    rgb = tint_rgb(cv.rgb, **tint)
    rgb = edge_pad(rgb, cv.a)
    stem = f'T_{name}'
    p = OUT / f'{stem}_BaseColor.png'
    save_rgba(p, rgb, cv.a)
    record(stem, [p] + save_normals(stem, cv.n), [f'ambientcg:{aid}'],
           {'columns': 4, 'seed': seed, 'layout': 'column i spans u in [i/4,(i+1)/4]; base at v=0, tip at v=1'}, 'strip_atlas')


def build_wheat_ears(seed=7, size=(1024, 1024)):
    rng = np.random.default_rng(seed)
    W, H = size
    cw = W // 4
    ppm = H / 0.20  # each column: 0.05 m x 0.20 m
    straw = load('ThatchedRoof001A', 'albedo', 'RGB')
    img = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(img)
    hmap = Image.new('L', (W, H), 0); dh = ImageDraw.Draw(hmap)
    for c in range(4):
        ripe = c < 2
        base_col = np.array((.86, .72, .42) if ripe else (.62, .70, .36))
        cx = c * cw + cw / 2
        ear_len = rng.uniform(.085, .10) * ppm
        stem_top = H - .045 * ppm
        # stem
        d.line([(cx, H), (cx, stem_top)], fill=tuple(int(255 * v) for v in base_col * .9) + (255,), width=6)
        dh.line([(cx, H), (cx, stem_top)], fill=150, width=6)
        nspk = 16
        for k in range(nspk):
            t = k / (nspk - 1)
            y = stem_top - t * ear_len
            side = 1 if k % 2 else -1
            sw, sh = .0065 * ppm * (1 - .35 * t), .011 * ppm
            ox = side * sw * .45
            col = base_col * rng.uniform(.88, 1.05)
            # awn
            if ripe or True:
                awn = rng.uniform(.04, .07) * ppm
                aa = math.radians(90 - side * rng.uniform(4, 12))
                x0, y0 = cx + ox, y - sh * .6
                d.line([(x0, y0), (x0 + math.cos(aa) * awn, y0 - math.sin(aa) * awn)],
                       fill=tuple(int(255 * v) for v in col * .95) + (230,), width=2)
            box = [cx + ox - sw / 2, y - sh, cx + ox + sw / 2, y]
            d.ellipse(box, fill=tuple(int(255 * v) for v in col) + (255,))
            dh.ellipse(box, fill=255)
    arr = np.asarray(img).astype(np.float32) / 255
    rgb, a = arr[..., :3], arr[..., 3]
    detail = np.asarray(Image.fromarray((straw * 255).astype(np.uint8)).resize((W, H)).convert('L')).astype(np.float32) / 255
    rgb = rgb * (0.75 + 0.5 * (detail[..., None] / max(detail.mean(), 1e-3)) * .5)
    hm = ndimage.gaussian_filter(np.asarray(hmap).astype(np.float32) / 255, 3)
    n = height_to_normal(hm * 40 + detail * 4, 1.0)
    rgb = edge_pad(np.clip(rgb, 0, 1), a)
    stem = 'T_wheat_Ear'
    p = OUT / f'{stem}_BaseColor.png'
    save_rgba(p, rgb, a)
    record(stem, [p] + save_normals(stem, n), ['ambientcg:ThatchedRoof001A (luminance detail only)'],
           {'columns': 4, 'column_m': [0.05, 0.20], 'seed': seed, 'note': 'columns 0-1 ripe gold, 2-3 green-gold'}, 'strip_atlas')


# ---------------------------------------------------------------------------
# procedural birch bark, cattail spike
# ---------------------------------------------------------------------------
def build_birch_bark(seed=11, size=(1024, 2048)):
    """1.0 m (U, circumference) x 2.0 m (V) tile."""
    rng = np.random.default_rng(seed)
    W, H = size
    ppm = W / 1.0
    base = fbm((H, W), rng, 6, 4, aspect=(4, 1))
    streak = fbm((H, W), rng, 5, 6, aspect=(8, .5))  # horizontal banding
    col = np.dstack([.90 + .06 * base, .88 + .05 * base, .82 + .05 * base]) * (0.92 + 0.12 * streak[..., None])
    col *= np.array([1.0, .985, .96])
    hmap = np.zeros((H, W), np.float32) + base * .3
    img = Image.new('L', (W, H), 0); d = ImageDraw.Draw(img)
    img2 = Image.new('L', (W, H), 0); d2 = ImageDraw.Draw(img2)
    for _ in range(1400):  # lenticels: short horizontal dark dashes
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        ln = rng.uniform(.01, .07) * ppm; th = rng.uniform(.0015, .004) * ppm
        d.ellipse([x - ln / 2, y - th / 2, x + ln / 2, y + th / 2], fill=int(rng.uniform(140, 255)))
    for _ in range(26):  # dark diamond scars / fissure patches
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        wv, hv = rng.uniform(.04, .14) * ppm, rng.uniform(.03, .08) * ppm
        pts = [(x - wv / 2, y), (x, y - hv / 2), (x + wv / 2, y), (x, y + hv / 2)]
        pts = [(px + rng.normal(0, wv * .1), py + rng.normal(0, hv * .1)) for px, py in pts]
        d2.polygon(pts, fill=255)
    for _ in range(40):  # peeling strips: light raised bands with thin dark edges
        y = rng.uniform(0, H); x = rng.uniform(0, W); ln = rng.uniform(.05, .25) * ppm; th = rng.uniform(.004, .012) * ppm
        d.line([(x, y + th), (x + ln, y + th + rng.normal(0, 2))], fill=200, width=2)
    # wrap seams: tile in X by blending a shifted copy
    m1 = ndimage.gaussian_filter(np.asarray(img).astype(np.float32) / 255, .8)
    m2 = ndimage.gaussian_filter(np.asarray(img2).astype(np.float32) / 255, 3)
    m2 = np.clip(m2 * (0.6 + .8 * fbm((H, W), rng, 4, 16)), 0, 1)
    dark = np.array([.13, .12, .11])
    col = col * (1 - m1[..., None] * .85) + dark * m1[..., None] * .85
    col = col * (1 - m2[..., None]) + dark * .8 * m2[..., None]
    hmap += -m1 * .6 - m2 * .9
    # make tileable (U and V) by cross-fading with half-shifted copies
    def tile(arr):
        ramp_x = np.abs(np.linspace(-1, 1, W))[None, :]
        ramp_y = np.abs(np.linspace(-1, 1, H))[:, None]
        sh = np.roll(arr, W // 2, axis=1)
        wx = np.clip((ramp_x - .7) / .3, 0, 1)
        if arr.ndim == 3: wx = wx[..., None]
        arr = arr * (1 - wx) + sh * wx
        sh = np.roll(arr, H // 2, axis=0)
        wy = np.clip((ramp_y - .8) / .2, 0, 1)
        if arr.ndim == 3: wy = wy[..., None]
        return arr * (1 - wy) + sh * wy
    col, hmap = tile(col), tile(hmap)
    rough = np.clip(.55 + .3 * m2 + .1 * base, 0, 1)
    stem = 'T_birch_Bark'
    p = OUT / f'{stem}_BaseColor.png'; save_rgb(p, col)
    pr = OUT / f'{stem}_Roughness.png'; save_rgb(pr, np.dstack([rough] * 3))
    record(stem, [p, pr] + save_normals(stem, height_to_normal(hmap, 6.0)), [],
           {'seed': seed, 'tile_m': [1.0, 2.0], 'method': 'numpy fBm + lenticel dashes + diamond scars'}, 'bark_tile')


def build_cattail(seed=13, size=(256, 512)):
    rng = np.random.default_rng(seed)
    W, H = size
    n = fbm((H, W), rng, 6, 8)
    fine = rng.random((H, W)).astype(np.float32)
    col = np.dstack([.33 + .08 * n, .21 + .05 * n, .12 + .03 * n]) * (0.85 + .3 * ndimage.gaussian_filter(fine, .7)[..., None])
    stem = 'T_cattail_Spike'
    p = OUT / f'{stem}_BaseColor.png'; save_rgb(p, col)
    record(stem, [p] + save_normals(stem, height_to_normal(n * 3 + fine * .3, 4)), [], {'seed': seed}, 'tile')


# ---------------------------------------------------------------------------
# hay bales
# ---------------------------------------------------------------------------
def recolour_hay(rgb, seed):
    rng = np.random.default_rng(seed)
    lum = (rgb * np.array([.2126, .7152, .0722])).sum(-1)
    lum = lum / lum.mean()
    hay = np.array([.80, .67, .40])
    var = fbm(lum.shape, rng, 4, 3)[..., None]
    col = hay * (lum[..., None] ** 1.3) * (0.85 + 0.25 * var)
    col = col * (1 - .25 * var) + np.array([.66, .62, .38]) * .25 * var  # greenish-grey patches
    return np.clip(col, 0, 1)


def build_hay(seed=17):
    alb = load('ThatchedRoof001A', 'albedo', 'RGB')
    ngl = load('ThatchedRoof001A', 'normal_gl', 'RGB') * 2 - 1
    rough = load('ThatchedRoof001A', 'roughness', 'L')
    side = recolour_hay(alb, seed)
    stem = 'T_hay_Side'
    p = OUT / f'{stem}_BaseColor.jpg'; save_rgb(p, side, quality=92)
    pr = OUT / f'{stem}_Roughness.jpg'; save_rgb(pr, np.dstack([rough] * 3), quality=90)
    record(stem, [p, pr] + save_normals(stem, ngl), ['ambientcg:ThatchedRoof001A'],
           {'seed': seed, 'note': 'recoloured to hay gold; fibres run along V'}, 'tile')
    build_hay_end(seed + 1)


def build_hay_end(seed, S=2048):
    """Photoreal round-bale end face (v2). No drawn spiral.

    Base = Poly Haven reed_roof_04 (photo of cut straw/reed butt ends, planar), recoloured to hay gold;
    overlay ~30 % of ThatchedRoof001A resampled in polar coordinates so fibres run tangentially (the rolled
    layers); concentric layering is a subtle (+-6 %) noise-warped radial modulation; outer rim blends to the
    wrapped side straw. Disc fills the UV square (centre 0.5, 0.5; radius 0.5).
    """
    rng = np.random.default_rng(seed)
    cut = load('reed_roof_04', 'albedo', 'RGB'); cut_n = load('reed_roof_04', 'normal_gl', 'RGB') * 2 - 1
    cut_r = load('reed_roof_04', 'roughness', 'L')
    fib = load('ThatchedRoof001A', 'albedo', 'RGB'); fib_n = load('ThatchedRoof001A', 'normal_gl', 'RGB') * 2 - 1
    hs, ws = cut.shape[:2]
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    dx, dy = (xx - S / 2) / (S / 2), (yy - S / 2) / (S / 2)
    r = np.sqrt(dx * dx + dy * dy); th = np.arctan2(dy, dx)
    # planar photo of cut ends; 1.5 m disc vs 2 m source tile -> sample at 0.75 scale
    samp = lambda arr, a, b: np.stack([ndimage.map_coordinates(arr[..., c], [a, b], order=1, mode='wrap') for c in range(arr.shape[2])], -1)
    # texture bombing: 4 rotated/offset copies blended by noise weights -> no single grain direction or roof rows
    base = np.zeros((S, S, 3), np.float32); bn = np.zeros((S, S, 3), np.float32); wsum = np.zeros((S, S, 1), np.float32)
    for k in range(4):
        rot = k * math.pi / 2 + rng.uniform(-.4, .4); ox, oy = rng.uniform(0, ws), rng.uniform(0, hs)
        cx, cy = xx * .75 * ws / S, yy * .75 * hs / S
        pu = (cx * math.cos(rot) - cy * math.sin(rot) + ox) % ws
        pv = (cx * math.sin(rot) + cy * math.cos(rot) + oy) % hs
        w = (fbm((S, S), rng, 3, 3) ** 14)[..., None] + 1e-9  # near-hard selection keeps photo detail sharp
        nk = samp(cut_n, pv, pu)
        nx = nk[..., 0] * math.cos(-rot) - nk[..., 1] * math.sin(-rot)
        ny = nk[..., 0] * math.sin(-rot) + nk[..., 1] * math.cos(-rot)
        base += samp(cut, pv, pu) * w; bn += np.dstack([nx, ny, nk[..., 2]]) * w; wsum += w
    base /= wsum; bn /= wsum
    pu, pv = (xx * .75 * ws / S) % ws, (yy * .75 * hs / S) % hs
    # polar fibres (tangential), circumference ~4.7 m at the rim
    warp = .012 * (fbm((S, S), rng, 4, 3) - .5)
    rr = r + warp
    fv = ((th / (2 * np.pi)) % 1.0) * hs * 2 % hs  # integer repeats -> no seam at theta wrap
    fu = (rr * ws * .75) % ws
    fibres = samp(fib, fv, fu)
    fn = samp(fib_n, fv, fu)
    ang = th + np.pi / 2
    fnx = fn[..., 0] * np.cos(ang) - fn[..., 1] * np.sin(ang)
    fny = fn[..., 0] * np.sin(ang) + fn[..., 1] * np.cos(ang)
    fn = np.dstack([fnx, -fny, fn[..., 2]])
    # layering: irregular concentric bands (~7 cm), soft, low amplitude
    layers = 10.5
    phase = rr * layers * (1 + .08 * (fbm((S, S), rng, 2, 2) - .5)) + 1.4 * (fbm((S, S), rng, 4, 3) - .5)
    band = .5 + .5 * np.cos(2 * np.pi * phase)
    band = ndimage.gaussian_filter(band ** 3, 3) * np.clip(fbm((S, S), rng, 4, 6) * 2.2 - .6, 0, 1)  # broken, narrow darker gaps between rolled layers
    w_f = (.38 + .25 * np.clip((r - .85) / .15, 0, 1))[..., None]  # tangential fibres dominate, a bit more at the rim
    lum_c = (base * np.array([.2126, .7152, .0722])).sum(-1, keepdims=True); lum_c /= lum_c.mean()
    lum_f = (fibres * np.array([.2126, .7152, .0722])).sum(-1, keepdims=True); lum_f /= lum_f.mean()
    lum = lum_c * (1 - w_f) + lum_f * w_f
    lum = lum * (1 - .10 * band[..., None]) * (1 - .10 * np.exp(-(r / .12) ** 2))[..., None]
    hay = np.array([.74, .64, .44])
    var = fbm((S, S), rng, 4, 3)[..., None]
    col = hay * np.clip(lum, 0, 3) ** 1.1 * (.86 + .22 * var)
    col = col * (1 - .22 * var) + np.array([.64, .60, .38]) * .22 * var * lum
    n = bn * (1 - w_f) + fn * w_f
    gy, gx = np.gradient(ndimage.gaussian_filter(band, 4))
    n = n + np.dstack([gx * 10, -gy * 10, np.zeros_like(r)])  # gaps are recessed
    rough = np.clip(ndimage.map_coordinates(cut_r, [pv, pu], order=1, mode='wrap') * .85 + .15, 0, 1)
    stem = 'T_hay_End'
    p = OUT / f'{stem}_BaseColor.jpg'; save_rgb(p, np.clip(col, 0, 1), quality=92)
    pr = OUT / f'{stem}_Roughness.jpg'; save_rgb(pr, np.dstack([rough] * 3), quality=90)
    record(stem, [p, pr] + save_normals(stem, n), ['polyhaven:reed_roof_04', 'ambientcg:ThatchedRoof001A'],
           {'seed': seed, 'version': 2, 'size_px': S, 'layers_per_radius': layers,
            'note': 'photo cut-straw ends (planar) + tangential straw fibres (polar) + subtle noisy concentric layering; '
                    'recoloured to hay gold; disc fills UV square'}, 'tile')


# ---------------------------------------------------------------------------
# bark sets copied from Poly Haven
# ---------------------------------------------------------------------------
BARKS = {'oak': 'bark_willow', 'apple': 'bark_brown_02', 'acacia': 'bark_willow_02', 'olive': 'jolcham_oak_bark_01',
         'palm_coconut': 'palm_tree_bark', 'palm_date': 'palm_bark', 'mangrove': 'chinese_hackberry_bark', 'grape': 'bark_brown_01'}


def copy_barks():
    prov = json.loads((SRC / 'provenance_v1.json').read_text(encoding='utf-8'))
    dims = {a['id']: a.get('dimensions_mm') for a in prov['assets']}
    for sp, aid in BARKS.items():
        files = []
        for m, tag in (('albedo', 'BaseColor'), ('normal_gl', 'Normal_GL'), ('normal_dx', 'Normal_DX'), ('roughness', 'Roughness')):
            dst = OUT / f'T_{sp}_Bark_{tag}.jpg'
            shutil.copyfile(src_dir(aid) / f'{m}_2k.jpg', dst)
            files.append(dst)
        record(f'T_{sp}_Bark', files, [f'polyhaven:{aid}'],
               {'tile_m': [round(d / 1000, 3) for d in dims[aid]] if dims[aid] else None, 'copied_unchanged': True}, 'bark_tile')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import sys
    if '--only-hay' in sys.argv:  # rebuild hay textures only; merge into the existing manifest
        build_hay()
        man = json.loads((OUT / 'textures_v1.json').read_text(encoding='utf-8'))
        new = {r['name']: r for r in records}
        man['textures'] = [new.pop(t['name'], t) for t in man['textures']] + list(new.values())
        man['updated_utc'] = datetime.now(timezone.utc).isoformat()
        (OUT / 'textures_v1.json').write_text(json.dumps(man, indent=2), encoding='utf-8')
        print('hay textures rebuilt:', [r['name'] for r in records])
        return
    copy_barks()
    build_birch_bark()
    for i, (sp, cfg) in enumerate(LEAF_CARDS.items()):
        cov = build_leaf_card(sp, cfg, seed=100 + i)
        print(sp, 'leaf card coverage', round(cov, 3))
    build_palm_frond('palm_coconut_Frond', 1.4, 5.6, .85, .035, 58,
                     dict(sat=1.05, gain=.9, mul=(.95, 1.0, .75)), seed=201)
    build_palm_frond('palm_date_Frond', 1.0, 4.0, .40, .025, 38,
                     dict(sat=.55, gain=.95, mul=(.9, 1.0, .95), add=(.03, .04, .05)), seed=202, stiff=True)
    build_column_atlas('corn_Leaf', 'Foliage001', dict(sat=1.1, gain=1.0, mul=(.9, 1.0, .8)), seed=301)
    build_column_atlas('reed_Leaf', 'Foliage001', dict(sat=.9, gain=.82, mul=(1.0, 1.0, .85)), seed=302)
    build_column_atlas('rice_Leaf', 'Foliage001', dict(sat=1.15, gain=1.1, mul=(1.0, 1.05, .7)), seed=303)
    build_column_atlas('reed_Plume', 'Foliage002', dict(sat=.6, gain=.75, mul=(.95, .78, .70)), seed=304, min_area=30000, fill_w=None)
    build_column_atlas('rice_Panicle', 'Foliage002', dict(sat=.9, gain=.95, mul=(1.0, .88, .45)), seed=305, min_area=30000, fill_w=None)
    build_wheat_ears()
    build_cattail()
    build_hay()
    man = {'schema': 'truthtracks.vegetation_textures.v1', 'generated_utc': datetime.now(timezone.utc).isoformat(),
           'generator': GENERATOR, 'source_provenance': (SRC / 'provenance_v1.json').relative_to(ROOT).as_posix(),
           'normal_convention': 'both *_Normal_GL (OpenGL, Blender) and *_Normal_DX (DirectX, Unreal) provided',
           'alpha': 'leaf/blade/frond BaseColor PNGs carry the opacity mask in A; colour is edge-padded under alpha',
           'textures': records}
    (OUT / 'textures_v1.json').write_text(json.dumps(man, indent=2), encoding='utf-8')
    print('textures:', len(records))


if __name__ == '__main__':
    main()
