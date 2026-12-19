"""MIT. Procedural sign-face and pseudo-glyph atlases for street furniture v1 (original work; no logos, brands or real text).

    street_furniture_atlas_v1.py [out_dir]   (default Saved/AssetStaging/street_furniture_v1)

T_SF_Signs.png  4096^2, 8 x 8 cells (tools/street_furniture_v1.py CELLS): Vienna-convention, MUTCD-style and Japanese-style
                generic regulatory faces drawn from geometric primitives; legends are generic words / numerals in DejaVu Sans
                Bold (Bitstream Vera licence, bundled with matplotlib); the Japanese stop legend is drawn as simple strokes.
                Each face is drawn at its plate's aspect ratio and resampled into its square cell (the plate UV spans 0..1).
T_SF_Glyphs.png 4096^2 RGBA, 4 x 16 cells of 1024 x 256: white shop-sign text on transparent ground (v2: readable generic
                business words, no brands). Rows 0-7: Latin business-type words in DejaVu Sans / Serif / Mono Bold (Bitstream
                Vera licence); rows 8-11: CJK words (family names, cafe / bread / ramen in kanji + katakana) drawn from an original
                stroke font (STROKES); rows 12-15: the same 16 CJK words as top-to-bottom vertical stacks, stored rotated 90 deg CCW
                (M_SF_Glyph rotates its UVs on tall faces and picks this copy). Text keeps its aspect: M_SF_Glyph letter- / pillar-
                boxes the cell to the face's width / height from the instance scale.
"""
import hashlib
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import street_furniture_v1 as SF  # noqa: E402

CELL = 512
SS = 2   # supersampling
RED, WHITE, BLUE, BLACK = (200, 16, 46), (245, 245, 242), (0, 82, 160), (18, 18, 18)
YELLOW, GREEN, YG = (250, 200, 20), (0, 110, 70), (200, 230, 30)


def font(px):
    from matplotlib import font_manager
    return ImageFont.truetype(font_manager.findfont('DejaVu Sans:bold'), int(px))


def text_c(d, xy, s, px, fill, W=None):
    f = font(px)
    while W and d.textlength(s, font=f) > W and px > 8:
        px *= .92; f = font(px)
    d.text(xy, s, font=f, fill=fill, anchor='mm')


def octagon(c, r):
    return [(c[0] + r * math.cos(math.pi / 8 + k * math.pi / 4), c[1] + r * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]


def pedestrian(d, cx, cy, h, fill, w=None):
    w = w or max(2, int(h * .09))
    head = (cx + h * .05, cy - h * .42)
    d.ellipse([head[0] - h * .08, head[1] - h * .08, head[0] + h * .08, head[1] + h * .08], fill=fill)
    hip = (cx - h * .02, cy + h * .08); sh = (cx + h * .03, cy - h * .28)
    d.line([sh, hip], fill=fill, width=w)
    d.line([hip, (cx + h * .18, cy + h * .45)], fill=fill, width=w); d.line([hip, (cx - h * .2, cy + h * .45)], fill=fill, width=w)
    d.line([(cx + h * .02, cy - h * .2), (cx + h * .22, cy - h * .02)], fill=fill, width=w)
    d.line([(cx + h * .02, cy - h * .2), (cx - h * .2, cy - h * .05)], fill=fill, width=w)


def bus(d, cx, cy, w, fill, bg):
    h = w * .62
    d.rounded_rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], radius=w * .08, fill=fill)
    for k in range(3):
        x0 = cx - w * .42 + k * w * .29
        d.rectangle([x0, cy - h * .38, x0 + w * .24, cy - h * .02], fill=bg)
    for x in (cx - w * .28, cx + w * .28):
        d.ellipse([x - w * .1, cy + h * .38, x + w * .1, cy + h * .58], fill=fill)
    d.rectangle([cx - w * .45, cy + h * .38, cx + w * .45, cy + h * .45], fill=bg)


def arrow(d, W, H, right, fill, frac=.7):
    cy = H / 2; L = W * frac; x0 = (W - L) / 2; x1 = x0 + L; t = H * .14
    head = H * .32
    if right:
        d.rectangle([x0, cy - t, x1 - head, cy + t], fill=fill); d.polygon([(x1 - head, cy - H * .3), (x1, cy), (x1 - head, cy + H * .3)], fill=fill)
    else:
        d.rectangle([x0 + head, cy - t, x1, cy + t], fill=fill); d.polygon([(x0 + head, cy - H * .3), (x0, cy), (x0 + head, cy + H * .3)], fill=fill)


def tomare(d, cx, cy, s, fill):
    """Simple-stroke Japanese stop legend (three characters), drawn as primitives."""
    w = max(3, int(s * .05))
    for k, x in enumerate((cx - s, cx, cx + s)):
        y0, y1 = cy - s * .4, cy + s * .4
        if k == 0:
            d.line([(x, y0), (x, y1)], fill=fill, width=w); d.line([(x, cy - s * .05), (x + s * .3, cy - s * .05)], fill=fill, width=w)
            d.line([(x - s * .3, cy), (x - s * .3, y1)], fill=fill, width=w); d.line([(x - s * .42, y1), (x + s * .42, y1)], fill=fill, width=w)
        elif k == 1:
            d.line([(x - s * .35, y0 + s * .12), (x + s * .35, y0 + s * .12)], fill=fill, width=w)
            d.line([(x - s * .3, cy - s * .08), (x + s * .3, cy - s * .08)], fill=fill, width=w)
            d.line([(x, y0), (x, cy + s * .15)], fill=fill, width=w)
            d.arc([x - s * .3, cy + s * .02, x + s * .15, y1], 200, 520, fill=fill, width=w)
        else:
            d.line([(x - s * .25, y0), (x - s * .25, y1)], fill=fill, width=w)
            d.line([(x - s * .4, cy - s * .15), (x - s * .05, cy - s * .2)], fill=fill, width=w)
            d.arc([x - s * .25, cy - s * .25, x + s * .35, y1 + s * .05], 250, 420, fill=fill, width=w)


def face(conv, name, aspect):
    """Draw one face at the plate aspect (w / h) -> RGB image."""
    H = CELL * SS; W = int(round(H * aspect)) if aspect >= 1 else H
    if aspect < 1:
        W, H = H, int(round(H / aspect))
    im = Image.new('RGB', (W, H), WHITE); d = ImageDraw.Draw(im)
    c = (W / 2, H / 2); R = min(W, H) / 2; b = R * .07
    if name == 'stop' and conv == 'japan':
        im.paste(WHITE, [0, 0, W, H]); d.polygon([(0, 0), (W, 0), (W / 2, H)], fill=WHITE)
        d.polygon([(W * .06, H * .03), (W * .94, H * .03), (W / 2, H * .93)], fill=RED)
        tomare(d, W / 2, H * .29, W * .2, WHITE)
    elif name in ('stop', 'stop_alto', 'stop_pare'):
        im.paste(RED, [0, 0, W, H]); d.polygon(octagon(c, R * 1.08), fill=WHITE); d.polygon(octagon(c, R * 1.08 - b * 1.4), fill=RED)
        if conv == 'japan':
            pass
        text_c(d, c, {'stop': 'STOP', 'stop_alto': 'ALTO', 'stop_pare': 'PARE'}[name], R * .62, WHITE, W * .78)
    elif name == 'yield':
        tri = [(0, 0), (W, 0), (W / 2, H)]
        im.paste(WHITE, [0, 0, W, H])
        d.polygon(tri, fill=RED)
        k = .2
        d.polygon([(W * k * .87, H * k * .35), (W * (1 - k * .87), H * k * .35), (W / 2, H * (1 - k * .9))], fill=WHITE)
        if conv == 'mutcd':
            text_c(d, (W / 2, H * .36), 'YIELD', H * .13, RED, W * .4)
    elif name == 'no_entry':
        im.paste(RED, [0, 0, W, H]); d.ellipse([0, 0, W, H], fill=RED)
        d.rectangle([W * .14, H * .41, W * .86, H * .59], fill=WHITE)
        if conv == 'mutcd':
            text_c(d, (W / 2, H * .27), 'DO NOT', H * .12, WHITE, W * .6); text_c(d, (W / 2, H * .73), 'ENTER', H * .12, WHITE, W * .6)
    elif name.startswith('one_way'):
        right = name.endswith('right')
        if conv == 'mutcd':
            im.paste(BLACK, [0, 0, W, H]); d.rectangle([b, b, W - b, H - b], outline=WHITE, width=int(b * .5))
            arrow(d, W, H, right, WHITE, .82); text_c(d, (W / 2 - (W * .06 if right else -W * .06), H / 2), 'ONE WAY', H * .2, BLACK, W * .5)
        else:
            im.paste(BLUE, [0, 0, W, H]); d.rectangle([b * .5, b * .5, W - b * .5, H - b * .5], outline=WHITE, width=int(b * .4)); arrow(d, W, H, right, WHITE, .72)
    elif name == 'parking':
        if conv == 'mutcd':
            d.rectangle([b * .5, b * .5, W - b * .5, H - b * .5], outline=GREEN, width=int(b * .5))
            text_c(d, (W / 2, H * .3), 'P', H * .32, GREEN); text_c(d, (W / 2, H * .6), '2 HOUR', H * .1, GREEN, W * .8); text_c(d, (W / 2, H * .76), 'PARKING', H * .1, GREEN, W * .8)
        else:
            im.paste(BLUE, [0, 0, W, H]); d.rectangle([b * .6, b * .6, W - b * .6, H - b * .6], outline=WHITE, width=int(b * .45))
            text_c(d, c, 'P', H * .72, WHITE)
    elif name == 'no_parking':
        if conv == 'mutcd':
            d.rectangle([b * .5, b * .5, W - b * .5, H - b * .5], outline=RED, width=int(b * .5))
            text_c(d, (W / 2, H * .22), 'NO', H * .1, RED); text_c(d, (W / 2, H * .36), 'PARKING', H * .1, RED, W * .8)
            r = W * .25; cc = (W / 2, H * .66)
            text_c(d, cc, 'P', r * 1.3, BLACK); d.ellipse([cc[0] - r, cc[1] - r, cc[0] + r, cc[1] + r], outline=RED, width=int(r * .18))
            d.line([(cc[0] - r * .7, cc[1] - r * .7), (cc[0] + r * .7, cc[1] + r * .7)], fill=RED, width=int(r * .18))
        else:
            im.paste(RED, [0, 0, W, H]); d.ellipse([W * .1, H * .1, W * .9, H * .9], fill=BLUE)
            d.line([(W * .2, H * .2), (W * .8, H * .8)], fill=RED, width=int(W * .1))
    elif name == 'ped_crossing':
        if conv == 'mutcd':
            im.paste(YG, [0, 0, W, H]); d.polygon([(W / 2, b), (W - b, H / 2), (W / 2, H - b), (b, H / 2)], outline=BLACK, width=int(b * .4))
            pedestrian(d, W / 2, H / 2, H * .5, BLACK)
        else:
            im.paste(BLUE, [0, 0, W, H]); d.rectangle([b * .6, b * .6, W - b * .6, H - b * .6], outline=WHITE, width=int(b * .45))
            d.polygon([(W / 2, H * .14), (W * .88, H * .84), (W * .12, H * .84)], fill=WHITE)
            for k in range(4):
                d.rectangle([W * (.3 + k * .12), H * .77, W * (.36 + k * .12), H * .81], fill=BLACK)
            pedestrian(d, W / 2, H * .56, H * .4, BLACK)
            if conv == 'japan':
                pedestrian(d, W * .4, H * .6, H * .3, BLACK)
    elif name == 'bus_stop':
        if conv == 'japan':
            im.paste(WHITE, [0, 0, W, H]); d.ellipse([0, 0, W, H], fill=BLUE); d.ellipse([W * .07, H * .07, W * .93, H * .93], fill=WHITE)
            bus(d, W / 2, H / 2, W * .55, BLUE, WHITE)
        elif conv == 'mutcd':
            d.rectangle([b * .5, b * .5, W - b * .5, H - b * .5], outline=BLUE, width=int(b * .5)); bus(d, W / 2, H * .4, W * .6, BLUE, WHITE)
            text_c(d, (W / 2, H * .8), 'BUS STOP', H * .12, BLUE, W * .82)
        else:
            im.paste(BLUE, [0, 0, W, H]); d.rectangle([b * .6, b * .6, W - b * .6, H - b * .6], outline=WHITE, width=int(b * .45))
            bus(d, W / 2, H / 2, W * .64, WHITE, BLUE)
    elif name == 'priority_road':
        im.paste(WHITE, [0, 0, W, H]); d.polygon([(W / 2, 0), (W, H / 2), (W / 2, H), (0, H / 2)], fill=BLACK)
        d.polygon([(W / 2, H * .03), (W * .97, H / 2), (W / 2, H * .97), (W * .03, H / 2)], fill=WHITE)
        d.polygon([(W / 2, H * .2), (W * .8, H / 2), (W / 2, H * .8), (W * .2, H / 2)], fill=YELLOW)
    elif name == 'hydrant_marker':
        if conv == 'japan':
            im.paste(RED, [0, 0, W, H]); d.ellipse([W * .08, H * .08, W * .92, H * .92], outline=WHITE, width=int(W * .06))
            d.rectangle([W * .3, H * .44, W * .7, H * .56], fill=WHITE)
        else:
            d.rectangle([b * .4, b * .4, W - b * .4, H - b * .4], outline=RED, width=int(b * .7))
            text_c(d, (W * .32, H / 2), 'H', H * .62, RED); text_c(d, (W * .72, H * .33), '80', H * .2, BLACK); text_c(d, (W * .72, H * .67), '4.5', H * .2, BLACK)
    elif name == 'street_name':
        bg, fg = {'mutcd': (GREEN, WHITE), 'japan': (BLUE, WHITE)}.get(conv, (WHITE, (30, 30, 34)))
        im.paste(bg, [0, 0, W, H]); d.rectangle([b * .3, b * .3, W - b * .3, H - b * .3], outline=fg, width=max(2, int(b * .25)))
        rnd = random.Random(f'{conv}:{name}')
        latin_word(d, rnd, W * .1, H * .5, H * .42, W * .82, fg)
    elif name.startswith('speed_'):
        v = name.split('_')[1]
        if conv == 'mutcd':
            d.rectangle([b * .4, b * .4, W - b * .4, H - b * .4], outline=BLACK, width=int(b * .45))
            text_c(d, (W / 2, H * .2), 'SPEED', H * .12, BLACK, W * .8); text_c(d, (W / 2, H * .34), 'LIMIT', H * .12, BLACK, W * .8)
            text_c(d, (W / 2, H * .68), v, H * .4, BLACK, W * .85)
        else:
            im.paste(WHITE, [0, 0, W, H]); d.ellipse([0, 0, W, H], fill=RED); d.ellipse([W * .13, H * .13, W * .87, H * .87], fill=WHITE)
            text_c(d, c, v, H * (.42 if len(v) < 3 else .34), BLUE if conv == 'japan' else BLACK, W * .66)
    elif name == 'ad_panel':
        rnd = random.Random('ad')
        for k in range(14):
            col = tuple(rnd.randint(40, 250) for _ in range(3))
            x0, y0 = rnd.uniform(0, W), rnd.uniform(0, H)
            d.ellipse([x0 - W * .3, y0 - H * .2, x0 + W * .3, y0 + H * .2], fill=col)
    return im


def latin_word(d, rnd, x, cy, h, maxw, fill):
    """Pseudo-Latin glyph run: stems, bowls and bars at x-height / cap height (no real letters intended)."""
    w = max(2, int(h * .13)); xh = h * .55
    while x < maxw:
        gw = h * rnd.uniform(.35, .62); kind = rnd.random()
        top = cy - (h / 2 if rnd.random() < .35 else xh - h / 2); bot = cy + h / 2
        if kind < .3:
            d.line([(x, top), (x, bot)], fill=fill, width=w); d.arc([x, cy, x + gw, bot], 180, 360 + 180, fill=fill, width=w)
        elif kind < .55:
            d.arc([x, top + (bot - top) * .1, x + gw, bot], 0, 360, fill=fill, width=w)
        elif kind < .75:
            d.line([(x, bot), (x + gw / 2, top), (x + gw, bot)], fill=fill, width=w)
        elif kind < .9:
            d.line([(x, top), (x, bot)], fill=fill, width=w); d.line([(x, top), (x + gw, top)], fill=fill, width=w); d.line([(x, cy), (x + gw * .8, cy)], fill=fill, width=w)
        else:
            d.line([(x, top), (x + gw, bot)], fill=fill, width=w); d.line([(x + gw, top), (x, bot)], fill=fill, width=w)
        x += gw + h * rnd.uniform(.12, .2)
        if rnd.random() < .18:
            x += h * .45
    return x


def cjk_glyph(d, rnd, x, y, s, fill):
    w = max(2, int(s * .08))
    n = rnd.randint(3, 7)
    if rnd.random() < .5:      # frame-like component
        d.line([(x + s * .15, y + s * .15), (x + s * .85, y + s * .15)], fill=fill, width=w)
        d.line([(x + s * .15, y + s * .15), (x + s * .15, y + s * .85)], fill=fill, width=w)
    for _ in range(n):
        k = rnd.random()
        if k < .4:
            yy = y + s * rnd.uniform(.15, .9); d.line([(x + s * rnd.uniform(.05, .35), yy), (x + s * rnd.uniform(.6, .95), yy)], fill=fill, width=w)
        elif k < .75:
            xx = x + s * rnd.uniform(.15, .85); d.line([(xx, y + s * rnd.uniform(.05, .35)), (xx, y + s * rnd.uniform(.6, .95))], fill=fill, width=w)
        else:
            x0 = x + s * rnd.uniform(.2, .8); y0 = y + s * rnd.uniform(.1, .5)
            d.line([(x0, y0), (x0 + s * rnd.uniform(-.3, .3), y0 + s * .35)], fill=fill, width=w)


LATIN_WORDS = ['CAFE', 'BAKERY', 'PHARMACY', 'BOOKS', 'DELI', 'FLOWERS', 'Hair Salon', 'OPTICIAN', 'LAUNDRY', 'HARDWARE', 'PIZZERIA',
               'Bistro', 'SHOES', 'TAILOR', 'DENTAL', 'FITNESS', 'MARKET', 'GROCERY', 'JEWELLERY', 'TOYS', 'FURNITURE', 'Tea Room',
               'NOODLE BAR', 'BARBER', 'BIKES', 'ELECTRONICS', 'NEWSAGENT', 'GALLERY', 'FLORIST', 'BUTCHER', 'Wine Bar', 'BAR']
LATIN_SUB = {'CAFE': 'COFFEE & CAKE', 'BAKERY': 'BREAD & PASTRY', 'PHARMACY': 'CHEMIST', 'MARKET': 'FRESH FOOD', 'GROCERY': 'FOOD & DRINK',
             'FURNITURE': 'HOME & LIVING', 'ELECTRONICS': 'PHONES & REPAIRS', 'BUTCHER': 'QUALITY MEATS'}
CJK_WORDS = ['\u5c71\u7530', '\u7530\u4e2d', '\u5c71\u672c', '\u4e2d\u5c71', '\u5927\u5c71', '\u6728\u4e0b', '\u4e0a\u7530', '\u5c71\u53e3',
             '\u30ab\u30d5\u30a7', '\u30d1\u30f3', '\u30e9\u30fc\u30e1\u30f3', '\u5c71\u7530\u30ab\u30d5\u30a7', '\u7530\u4e2d\u30d1\u30f3',
             '\u5927\u5c71\u30e9\u30fc\u30e1\u30f3', '\u4e2d\u5c71\u30ab\u30d5\u30a7', '\u6728\u4e0b\u30d1\u30f3']
# Original stroke font for the CJK sign words (unit box, y down): polylines; ('o', cx, cy, r) = small circle (handakuten).
# Characters: yama, ta, naka, hon, ki, shita, ue, oo, kuchi (kanji); ka, fu, small e, pa, n, ra, me, long-vowel bar (katakana).
STROKES = {
    '\u5c71': [[(.5, .08), (.5, .86)], [(.14, .38), (.14, .86)], [(.86, .38), (.86, .86)], [(.14, .86), (.86, .86)]],
    '\u7530': [[(.14, .14), (.86, .14), (.86, .88), (.14, .88), (.14, .14)], [(.5, .14), (.5, .88)], [(.14, .51), (.86, .51)]],
    '\u4e2d': [[(.18, .3), (.82, .3), (.82, .66), (.18, .66), (.18, .3)], [(.5, .06), (.5, .96)]],
    '\u672c': [[(.08, .3), (.92, .3)], [(.5, .06), (.5, .96)], [(.48, .32), (.1, .78)], [(.52, .32), (.9, .78)], [(.3, .74), (.7, .74)]],
    '\u6728': [[(.08, .32), (.92, .32)], [(.5, .06), (.5, .96)], [(.48, .34), (.1, .8)], [(.52, .34), (.9, .8)]],
    '\u4e0b': [[(.08, .14), (.92, .14)], [(.48, .14), (.48, .96)], [(.54, .42), (.76, .6)]],
    '\u4e0a': [[(.46, .08), (.46, .86)], [(.46, .46), (.82, .46)], [(.06, .86), (.94, .86)]],
    '\u5927': [[(.08, .38), (.92, .38)], [(.5, .06), (.5, .4), (.12, .94)], [(.52, .44), (.9, .94)]],
    '\u53e3': [[(.18, .2), (.82, .2), (.82, .82), (.18, .82), (.18, .2)]],
    '\u30ab': [[(.12, .34), (.84, .34), (.8, .86), (.64, .78)], [(.46, .08), (.42, .52), (.14, .92)]],
    '\u30d5': [[(.14, .22), (.84, .22), (.74, .6), (.32, .92)]],
    '\u30a7': [[(.28, .48), (.72, .48)], [(.5, .48), (.5, .86)], [(.22, .86), (.78, .86)]],
    '\u30d1': [[(.36, .26), (.12, .86)], [(.6, .26), (.9, .86)], ('o', .86, .14, .08)],
    '\u30f3': [[(.14, .22), (.32, .38)], [(.14, .88), (.56, .7), (.9, .2)]],
    '\u30e9': [[(.24, .14), (.76, .14)], [(.14, .38), (.84, .38), (.74, .66), (.34, .94)]],
    '\u30fc': [[(.08, .5), (.92, .5)]],
    '\u30e1': [[(.78, .12), (.2, .9)], [(.3, .4), (.82, .76)]],
}


def _font_px(name, px):
    from matplotlib import font_manager
    return ImageFont.truetype(font_manager.findfont(name), int(px))


def cjk_word(d, word, x, y, s, fill, vertical=False):
    """Draw a word from STROKES, glyph box s x s, starting at (x, y); left-to-right or top-to-bottom."""
    w = max(3, int(s * .085))
    for k, ch in enumerate(word):
        ox, oy = (x, y + k * s * 1.06) if vertical else (x + k * s * 1.06, y)
        ss = s * (.62 if ch == '\u30a7' else 1.)
        ox2, oy2 = ox + (s - ss) / 2, oy + (s - ss) * .8
        strokes = [[(.5, .1), (.5, .9)]] if (ch == '\u30fc' and vertical) else STROKES[ch]
        for st in strokes:
            if st[0] == 'o':
                _, cx, cy, r = st
                d.ellipse([ox2 + (cx - r) * ss, oy2 + (cy - r) * ss, ox2 + (cx + r) * ss, oy2 + (cy + r) * ss], outline=fill, width=max(2, w // 2))
                continue
            pts = [(ox2 + px * ss, oy2 + py * ss) for px, py in st]
            d.line(pts, fill=fill, width=w, joint='curve')
            for px, py in pts[:1] + pts[-1:]:
                d.ellipse([px - w / 2, py - w / 2, px + w / 2, py + w / 2], fill=fill)


def glyph_atlas(out):
    cw, ch, cols, rows = 1024 * SS // 2, 256 * SS // 2, 4, 16
    im = Image.new('RGBA', (cw * cols, ch * rows), (255, 255, 255, 0))
    white = (255, 255, 255, 255)
    fonts = ['DejaVu Sans:bold', 'DejaVu Serif:bold', 'DejaVu Sans:bold', 'DejaVu Sans Mono:bold']
    for i, word in enumerate(LATIN_WORDS):                           # rows 0-7: Latin, horizontal
        r, c = divmod(i, cols)
        cell = Image.new('RGBA', (cw, ch), (255, 255, 255, 0)); d = ImageDraw.Draw(cell)
        rnd = random.Random(f'glyph2:{i}')
        fname = fonts[i % len(fonts)]
        sub = LATIN_SUB.get(word) if rnd.random() < .7 else None
        px = ch * (.5 if sub else .62)
        f = _font_px(fname, px)
        while d.textlength(word, font=f) > cw * .86 and px > 20:
            px *= .94; f = _font_px(fname, px)
        d.text((cw / 2, ch * (.4 if sub else .5)), word, font=f, fill=white, anchor='mm')
        if sub:
            d.text((cw / 2, ch * .8), sub, font=_font_px('DejaVu Sans:bold', ch * .17), fill=white, anchor='mm')
        im.paste(cell, (c * cw, r * ch))
    for i, word in enumerate(CJK_WORDS):                             # rows 8-11: CJK horizontal; rows 12-15: vertical, rotated
        r, c = divmod(i, cols)
        cell = Image.new('RGBA', (cw, ch), (255, 255, 255, 0)); d = ImageDraw.Draw(cell)
        n = len(word); s = min(ch * .7, cw * .88 / (n * 1.06))
        cjk_word(d, word, (cw - n * s * 1.06 + s * .06) / 2, (ch - s) / 2, s, white)
        im.paste(cell, (c * cw, (8 + r) * ch))
        tall = Image.new('RGBA', (ch, cw), (255, 255, 255, 0)); d = ImageDraw.Draw(tall)
        s = min(ch * .72, cw * .88 / (n * 1.06))
        cjk_word(d, word, (ch - s) / 2, (cw - n * s * 1.06 + s * .06) / 2, s, white, vertical=True)
        im.paste(tall.rotate(90, expand=True), (c * cw, (12 + r) * ch))
    im.save(out)


def sign_atlas(out):
    g = SF.ATLAS_GRID
    atlas = Image.new('RGB', (CELL * g, CELL * g), WHITE)
    for name, idx in SF.CELLS.items():
        conv, f = (name.split(':') + [''])[:2] if ':' in name else ('vienna', name)
        _, (w, h) = SF.sign_shape(conv, f) if ':' in name else ('', (1., 1.))
        im = face(conv, f, w / h).resize((CELL, CELL), Image.LANCZOS)
        atlas.paste(im, ((idx % g) * CELL, (idx // g) * CELL))
    atlas.save(out)


if __name__ == '__main__':
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'Saved/AssetStaging/street_furniture_v1'
    out.mkdir(parents=True, exist_ok=True)
    sign_atlas(out / 'T_SF_Signs.png'); glyph_atlas(out / 'T_SF_Glyphs.png')
    rec = {p: hashlib.sha256((out / p).read_bytes()).hexdigest() for p in ('T_SF_Signs.png', 'T_SF_Glyphs.png')}
    print(json.dumps(rec))
