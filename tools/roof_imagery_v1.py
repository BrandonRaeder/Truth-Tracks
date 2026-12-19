"""MIT. Roof appearance from the scene's own imagery (roof imagery v1).

Per roof: sample the scene imagery (terrain.imagery_file; DRAPP/NAIP true-ortho or Sentinel) under the eroded roof
polygon, drop shadows (absolute + relative darkness, blue-shifted dark pixels), take the median linear colour of the lit
pixels and a high-frequency texture measure. Reliable samples decide the roof colour and surface kind (white/grey TPO,
gravel ballast, dark EPDM/bitumen, green roof); unreliable roofs (shadowed by towers, too small for the pixel size)
use a plausible mapped roof:colour or a deterministic pick from this scene's own reliable roof palette.
Imagery is display-only evidence for appearance; never geometry. No Google-derived content.
"""
import hashlib
import math

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

Image.MAX_IMAGE_PIXELS = None
VERSION = 'roof_imagery_v1'
MASTER = '/Game/Buildings/RoofV3/M_RoofMembraneV1.M_RoofMembraneV1'
KINDS = {'tpo': 0, 'gravel': 1, 'dark': 2, 'green': 3, 'pitched': 4}
ASSET = {'tpo': 'Concrete034', 'gravel': 'gravel_stones', 'dark': 'bitumen', 'green': 'Moss001'}
# generic flat-roof palette when a scene has no reliable roof evidence (linear albedo, weight)
GENERIC = [('tpo', (0.62, 0.62, 0.6), 0.32), ('tpo', (0.42, 0.42, 0.41), 0.2), ('gravel', (0.3, 0.28, 0.25), 0.28),
           ('dark', (0.07, 0.07, 0.075), 0.14), ('green', (0.12, 0.15, 0.06), 0.06)]
COLOURS = {'white': '#eeeeea', 'grey': '#808080', 'gray': '#808080', 'red': '#993f32', 'brown': '#73533a', 'beige': '#d6c8a9',
           'yellow': '#d5c074', 'blue': '#55758a', 'green': '#6c7960', 'black': '#252729', 'dark_grey': '#4c4c4c', 'darkgrey': '#4c4c4c',
           'light_grey': '#bdbdbd', 'lightgrey': '#bdbdbd', 'tan': '#d2b48c', 'silver': '#c0c0c0'}


def unit(identity, channel):
    return int.from_bytes(hashlib.sha256(f'{VERSION}/{identity}/{channel}'.encode()).digest()[:8], 'big') / 2 ** 64


def lin(v):
    v = np.asarray(v, np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def lum(c):
    c = np.asarray(c)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def mapped_colour(raw):
    if not raw:
        return None
    v = COLOURS.get(str(raw).strip().lower(), str(raw).strip().lower())
    if len(v) != 7 or v[0] != '#':
        return None
    try:
        return [float(x) for x in lin([int(v[i:i + 2], 16) / 255 for i in (1, 3, 5)])]
    except ValueError:
        return None


class Imagery:
    def __init__(self, path, extent):
        self.img = np.asarray(Image.open(path).convert('RGB'))
        self.h, self.w = self.img.shape[:2]
        self.ext = extent
        self.px = (extent['east_m'] - extent['west_m']) / self.w

    def window(self, poly):
        e = self.ext; minx, miny, maxx, maxy = poly.bounds
        c0 = int(math.floor((minx - e['west_m']) / self.px)) - 1; c1 = int(math.ceil((maxx - e['west_m']) / self.px)) + 1
        r0 = int(math.floor((e['north_m'] - maxy) / self.px)) - 1; r1 = int(math.ceil((e['north_m'] - miny) / self.px)) + 1
        if c0 < 0 or r0 < 0 or c1 > self.w or r1 > self.h or c1 - c0 < 2 or r1 - r0 < 2:
            return None
        mask = Image.new('L', (c1 - c0, r1 - r0), 0)
        rings = [poly] if poly.geom_type == 'Polygon' else list(poly.geoms)
        d = ImageDraw.Draw(mask)
        for p in rings:
            d.polygon([((x - e['west_m']) / self.px - c0, (e['north_m'] - y) / self.px - r0) for x, y in p.exterior.coords], fill=255)
            for hole in p.interiors:
                d.polygon([((x - e['west_m']) / self.px - c0, (e['north_m'] - y) / self.px - r0) for x, y in hole.coords], fill=0)
        return self.img[r0:r1, c0:c1], np.asarray(mask) > 127


def sample(imagery, ring):
    """Lit-pixel median colour of one roof polygon; dict with reliability, or None outside the imagery."""
    poly = Polygon([p[:2] for p in ring]).buffer(0)
    if poly.is_empty or poly.area < 4:
        return None
    px = imagery.px
    erode = max(0.8, 1.5 * px) if px <= 2 else px
    core = poly.buffer(-erode)
    if core.is_empty or core.area < max(4.0, 3 * px * px):
        core = poly.buffer(-0.3 if px <= 2 else -0.5 * px)
    if core.is_empty:
        return dict(reliable=False, reason='roof smaller than imagery support')
    win = imagery.window(core)
    if win is None:
        return None
    rgb, mask = win
    n = int(mask.sum())
    if n < (25 if px <= 2 else 3):
        return dict(reliable=False, reason='too few imagery pixels', pixels=n)
    c = lin(rgb[mask].astype(np.float64) / 255.0)
    y = lum(c)
    p80 = float(np.percentile(y, 80))
    blue = (c[:, 2] > 1.2 * np.maximum(c[:, 0], 1e-4)) & (y < 0.12)
    lit = (y >= max(0.03, 0.42 * p80)) & ~blue
    frac = float(lit.mean())
    if lit.sum() < max(3, 0.25 * n) or (px <= 2 and frac < 0.35):
        return dict(reliable=False, reason='roof mostly in shadow', lit_fraction=round(frac, 3), pixels=n)
    med = np.median(c[lit], axis=0)
    # high-frequency texture (gravel ballast vs smooth membrane): local luminance deviation at imagery resolution
    texture = None
    if px <= 0.3:
        from scipy import ndimage
        yy = lum(lin(rgb.astype(np.float64) / 255.0))
        hf = np.abs(yy - ndimage.uniform_filter(yy, 5))
        sel = mask & (yy >= max(0.03, 0.42 * p80))
        texture = float(np.median(hf[sel]) / max(float(lum(med)), 1e-3)) if sel.sum() > 20 else None
    return dict(reliable=True, coarse=px > 2, rgb=[float(v) for v in med], lit_fraction=round(frac, 3), pixels=n, texture=texture,
                spread=float(np.percentile(y[lit], 90) / max(np.percentile(y[lit], 10), 1e-3)))


def classify(rgb, texture):
    r, g, b = rgb; y = float(lum(np.array(rgb)))
    if g > 1.08 * r and g > 1.05 * b and y < 0.35:
        return 'green'
    if y >= 0.40:
        return 'tpo'
    if y < 0.075:
        return 'dark'
    sat = (max(rgb) - min(rgb)) / max(max(rgb), 1e-4)
    if (texture is not None and texture > 0.045) or sat > 0.2:
        return 'gravel'
    return 'tpo'


def clamp_albedo(rgb, lo=0.035, hi=0.7):
    y = float(lum(np.array(rgb)))
    s = hi / y if y > hi else (lo / y if 0 < y < lo else 1.0)
    return [round(min(1.0, v * s), 5) for v in rgb]


def plausible_flat(rgb):
    y = float(lum(np.array(rgb))); sat = (max(rgb) - min(rgb)) / max(max(rgb), 1e-4)
    return 0.03 <= y <= 0.8 and sat <= 0.45


def roof_frame(ring):
    poly = Polygon([p[:2] for p in ring])
    obb = list(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    e = max(((obb[i], obb[(i + 1) % 4]) for i in range(4)), key=lambda ab: math.dist(*ab))
    ang = math.atan2(e[1][1] - e[0][1], e[1][0] - e[0][0])
    c = poly.centroid
    # UE world metres: X = east, Y = -north; the angle flips with Y
    return [round(c.x, 3), round(-c.y, 3), round(-ang, 5)]


def spec(library, kind, albedo, package, identity, stain, frame, pitched_asset=None):
    asset = pitched_asset or ASSET[kind]
    a = library['assets'][asset]
    mean = a.get('mean_linear_rgb') or [0.3, 0.3, 0.3]
    mul = [round(min(8.0, max(0.05, t / max(m, 1e-3))), 5) for t, m in zip(albedo, mean)]
    out = dict(asset=asset, role='membrane_flat' if kind != 'green' else 'green_roof', color_texture=package(asset, 'color'),
               normal_texture=package(asset, 'normal'), roughness_texture=package(asset, 'roughness'),
               tile_m=float(a.get('tile_m') or 2.0), mul=mul, normal_convention=a.get('normal_convention', 'DirectX'),
               selected_by=VERSION, master=MASTER,
               scalars=dict(Kind=float(KINDS[kind]), Stain=round(stain, 3), Seed=round(unit(identity, 'seed') * 97.0, 3)),
               vectors=dict(Frame=frame + [0.0]))
    return out


def scene_palette(records):
    pal = [(r['kind'], tuple(r['albedo_linear'])) for r in records if r.get('source') == 'imagery' and r['kind'] not in ('pitched', 'tile') and not r.get('coarse')]
    return pal


# Regional flat-roof priors (regional buildings v1) for roofs the imagery cannot resolve: sun-bleached light concrete /
# lime-plaster roofs in hot dry regions, weathered grey concrete slabs in the humid tropics and East Asia.
REGIONAL_GENERIC = {
    'hot_dry': [('tpo', (0.52, 0.47, 0.39), 0.35), ('tpo', (0.43, 0.39, 0.32), 0.3), ('gravel', (0.34, 0.3, 0.24), 0.2),
                ('tpo', (0.6, 0.58, 0.53), 0.15)],
    'humid_concrete': [('tpo', (0.3, 0.3, 0.28), 0.35), ('tpo', (0.22, 0.22, 0.21), 0.3), ('dark', (0.11, 0.11, 0.105), 0.15),
                       ('tpo', (0.42, 0.41, 0.38), 0.2)],
}
REGION_GENERIC = {'middle_east_north_africa': 'hot_dry', 'middle_east_gulf': 'hot_dry', 'south_asia': 'humid_concrete',
                  'southeast_asia': 'humid_concrete', 'east_asia': 'humid_concrete', 'japan': 'humid_concrete', 'latin_america': 'humid_concrete',
                  'sub_saharan_africa': 'humid_concrete', 'himalaya_high_asia': 'humid_concrete'}


def generic_for(region):
    return REGIONAL_GENERIC.get(REGION_GENERIC.get(region or ''), GENERIC)


def pick_palette(identity, palette, region=None):
    if len(palette) >= 8:
        return palette[int(unit(identity, 'palette') * len(palette)) % len(palette)]
    table = generic_for(region)
    x = unit(identity, 'generic') * sum(w for _, _, w in table)
    for k, c, w in table:
        x -= w
        if x < 0:
            return k, c
    return table[-1][:2]
