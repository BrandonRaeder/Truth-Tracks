"""MIT. Shop signs v1 (facades v2): business-type words by OSM tag and local script, and the glyph atlas they are drawn from.

    category(tags, key)           -> one of CATEGORIES (OSM shop / amenity / cuisine / craft / healthcare; hash fallback)
    script_for(country_code)      -> atlas block name (Latin language, Cyrillic, Arabic, Hanzi, Japanese, Hangul)
    cell(block, category)         -> atlas cell index (M_SF_Glyph v3: 8 x 32 cells of 512 x 128 px)
    glyph_atlas(path)             -> writes T_SF_Glyphs.png (4096 x 4096 RGBA, white text on transparent)

Atlas layout: blocks of 16 cells (one per category): 0 en, 1 es, 2 fr, 3 de, 4 it, 5 pt, 6 nl (rows 0-13), 7 Cyrillic,
8 Arabic, 9 Hanzi, 10 Japanese, 11 Hangul; blocks 12-14 = the Hanzi / Japanese / Hangul words as top-to-bottom vertical
stacks stored rotated 90 deg CCW (M_SF_Glyph picks them on tall faces). Latin and Cyrillic use DejaVu Sans / Serif / Mono
Bold (Bitstream Vera licence, bundled with matplotlib); Arabic uses DejaVu Sans presentation forms shaped here (contextual
joining, right-to-left); Hanzi, Japanese kana and Hangul are drawn from an original stroke font (STROKES, JAMO below).
Generic words only, no brands or real business names.
"""
import hashlib
import unicodedata

from PIL import Image, ImageDraw, ImageFont

CATEGORIES = ['cafe', 'bakery', 'pharmacy', 'books', 'restaurant', 'grocery', 'clothes', 'hair', 'florist', 'hardware', 'bar', 'butcher',
              'optician', 'electronics', 'shoes', 'market']
BLOCKS = ['en', 'es', 'fr', 'de', 'it', 'pt', 'nl', 'ru', 'ar', 'zh', 'ja', 'ko']
WORDS = {
    'en': ['CAFE', 'BAKERY', 'PHARMACY', 'BOOKS', 'RESTAURANT', 'GROCERY', 'FASHION', 'Hair Salon', 'FLORIST', 'HARDWARE', 'BAR', 'BUTCHER',
           'OPTICIAN', 'ELECTRONICS', 'SHOES', 'MARKET'],
    'es': ['CAFETERÍA', 'PANADERÍA', 'FARMACIA', 'LIBRERÍA', 'RESTAURANTE', 'ALIMENTACIÓN', 'MODA', 'PELUQUERÍA', 'FLORISTERÍA', 'FERRETERÍA',
           'BAR', 'CARNICERÍA', 'ÓPTICA', 'ELECTRÓNICA', 'ZAPATERÍA', 'MERCADO'],
    'fr': ['CAFÉ', 'BOULANGERIE', 'PHARMACIE', 'LIBRAIRIE', 'RESTAURANT', 'ÉPICERIE', 'MODE', 'COIFFURE', 'FLEURISTE', 'QUINCAILLERIE', 'BAR',
           'BOUCHERIE', 'OPTICIEN', 'ÉLECTRONIQUE', 'CHAUSSURES', 'MARCHÉ'],
    'de': ['CAFÉ', 'BÄCKEREI', 'APOTHEKE', 'BUCHHANDLUNG', 'RESTAURANT', 'LEBENSMITTEL', 'MODE', 'FRISEUR', 'BLUMEN', 'EISENWAREN', 'BAR',
           'METZGEREI', 'OPTIKER', 'ELEKTRONIK', 'SCHUHE', 'MARKT'],
    'it': ['CAFFÈ', 'PANETTERIA', 'FARMACIA', 'LIBRERIA', 'RISTORANTE', 'ALIMENTARI', 'MODA', 'PARRUCCHIERE', 'FIORAIO', 'FERRAMENTA', 'BAR',
           'MACELLERIA', 'OTTICA', 'ELETTRONICA', 'CALZATURE', 'MERCATO'],
    'pt': ['CAFÉ', 'PADARIA', 'FARMÁCIA', 'LIVRARIA', 'RESTAURANTE', 'MERCEARIA', 'MODA', 'CABELEIREIRO', 'FLORICULTURA', 'FERRAGENS', 'BAR',
           'AÇOUGUE', 'ÓTICA', 'ELETRÔNICOS', 'CALÇADOS', 'MERCADO'],
    'nl': ['KOFFIE', 'BAKKERIJ', 'APOTHEEK', 'BOEKHANDEL', 'RESTAURANT', 'SUPERMARKT', 'MODE', 'KAPPER', 'BLOEMEN', 'IJZERWAREN', 'CAFÉ',
           'SLAGERIJ', 'OPTICIEN', 'ELEKTRONICA', 'SCHOENEN', 'MARKT'],
    'ru': ['КОФЕЙНЯ', 'ПЕКАРНЯ', 'АПТЕКА', 'КНИГИ', 'РЕСТОРАН', 'ПРОДУКТЫ', 'ОДЕЖДА', 'ПАРИКМАХЕРСКАЯ', 'ЦВЕТЫ', 'ХОЗТОВАРЫ', 'БАР', 'МЯСО',
           'ОПТИКА', 'ЭЛЕКТРОНИКА', 'ОБУВЬ', 'РЫНОК'],
    'ar': ['مقهى', 'مخبز', 'صيدلية', 'مكتبة', 'مطعم', 'بقالة', 'أزياء', 'حلاق', 'زهور', 'أدوات', 'عصائر', 'ملحمة', 'نظارات', 'إلكترونيات',
           'أحذية', 'سوق'],
    'zh': ['小吃', '包子', '药店', '书店', '王记', '米店', '衣店', '美发', '花店', '五金', '酒', '肉店', '李记', '电子', '中大', '市场'],
    'ja': ['カフェ', 'パン', 'ドラッグ', 'ブックス', 'ラーメン', 'スーパー', 'ブティック', 'ヘアサロン', 'フラワー', 'ツール', 'バー', 'ミート',
           'メガネ', 'デンキ', 'シューズ', 'マーケット'],
    'ko': ['카페', '빵집', '약국', '서점', '식당', '마트', '옷가게', '미용실', '꽃집', '철물점', '바', '정육점', '안경', '전자', '신발', '시장'],
}
VERTICAL = {'zh': 12, 'ja': 13, 'ko': 14}
LANG = {'es': 'ES MX AR CO CL PE VE EC GT CU BO DO HN PY SV NI CR PA UY GQ', 'fr': 'FR LU MC SN CI ML BF NE TG BJ GN CM GA CG CD MG HT',
        'de': 'DE AT CH LI', 'it': 'IT SM VA', 'pt': 'PT BR AO MZ CV GW ST TL', 'nl': 'NL BE SR',
        'ru': 'RU UA BY KZ KG TJ BG RS MK MN', 'ar': 'SA AE EG MA DZ TN LY JO LB SY IQ KW QA BH OM YE SD PS MR',
        'zh': 'CN TW HK MO SG', 'ja': 'JP', 'ko': 'KR KP'}
COUNTRY = {cc: lang for lang, ccs in LANG.items() for cc in ccs.split()}

TAGS = {  # OSM value -> category (shop=*, amenity=*, craft=*, healthcare=*)
    'cafe': 'cafe', 'coffee': 'cafe', 'tea': 'cafe', 'ice_cream': 'cafe', 'bakery': 'bakery', 'pastry': 'bakery', 'confectionery': 'bakery',
    'pharmacy': 'pharmacy', 'chemist': 'pharmacy', 'medical_supply': 'pharmacy', 'books': 'books', 'stationery': 'books', 'newsagent': 'books',
    'restaurant': 'restaurant', 'fast_food': 'restaurant', 'food_court': 'restaurant', 'deli': 'grocery', 'convenience': 'grocery',
    'supermarket': 'grocery', 'greengrocer': 'grocery', 'general': 'grocery', 'kiosk': 'grocery', 'alcohol': 'bar', 'beverages': 'bar',
    'clothes': 'clothes', 'boutique': 'clothes', 'fashion': 'clothes', 'tailor': 'clothes', 'fabric': 'clothes', 'bag': 'clothes',
    'hairdresser': 'hair', 'beauty': 'hair', 'cosmetics': 'hair', 'barber': 'hair', 'florist': 'florist', 'garden_centre': 'florist',
    'hardware': 'hardware', 'doityourself': 'hardware', 'trade': 'hardware', 'paint': 'hardware', 'bar': 'bar', 'pub': 'bar', 'biergarten': 'bar',
    'nightclub': 'bar', 'wine': 'bar', 'butcher': 'butcher', 'seafood': 'butcher', 'optician': 'optician', 'electronics': 'electronics',
    'mobile_phone': 'electronics', 'computer': 'electronics', 'hifi': 'electronics', 'appliance': 'electronics', 'shoes': 'shoes',
    'marketplace': 'market', 'mall': 'market', 'department_store': 'market', 'variety_store': 'market', 'jewelry': 'clothes', 'gift': 'market',
}
FALLBACK = {'restaurant': 4, 'cafe': 3, 'grocery': 3, 'clothes': 2, 'hair': 2, 'bakery': 2, 'pharmacy': 1, 'bar': 1, 'electronics': 1, 'shoes': 1,
            'florist': 1, 'books': 1, 'optician': 1, 'butcher': 1, 'hardware': 1, 'market': 1}


def _unit(*k):
    return int.from_bytes(hashlib.sha256('shop_signs_v1/'.join(map(str, k)).encode()).digest()[:8], 'big') / 2 ** 64


def category(tags, key):
    tags = tags or {}
    for k in ('shop', 'amenity', 'craft', 'healthcare'):
        v = str(tags.get(k, '')).lower().split(';')[0].strip()
        if v in TAGS:
            return TAGS[v], f'{k}={v}'
    if tags.get('cuisine'):
        return 'restaurant', 'cuisine'
    x = _unit(key) * sum(FALLBACK.values())
    for c, w in FALLBACK.items():
        x -= w
        if x < 0:
            return c, 'hash'
    return 'restaurant', 'hash'


def script_for(cc):
    return COUNTRY.get(str(cc or '').upper(), 'en')


def cell(block, cat):
    return BLOCKS.index(block) * 16 + CATEGORIES.index(cat)


# ------------------------------------------------------------------------------------------------ stroke fonts (y down)
DAK = [[(.8, .03), (.86, .15)], [(.92, .02), (.98, .13)]]          # dakuten
HAN = ('o', .9, .1, .07)                                             # handakuten
K = {   # katakana
    'ア': [[(.15, .15), (.85, .15), (.72, .38), (.55, .48)], [(.5, .3), (.45, .65), (.22, .92)]],
    'イ': [[(.75, .1), (.22, .58)], [(.55, .38), (.55, .95)]],
    'エ': [[(.2, .2), (.8, .2)], [(.5, .2), (.5, .82)], [(.08, .82), (.92, .82)]],
    'カ': [[(.12, .34), (.84, .34), (.8, .86), (.64, .78)], [(.46, .08), (.42, .52), (.14, .92)]],
    'キ': [[(.15, .35), (.85, .3)], [(.12, .6), (.88, .55)], [(.42, .08), (.6, .94)]],
    'ク': [[(.4, .08), (.15, .45)], [(.38, .25), (.85, .25), (.7, .6), (.35, .93)]],
    'ケ': [[(.35, .08), (.12, .5)], [(.28, .35), (.88, .35)], [(.62, .35), (.55, .7), (.35, .95)]],
    'サ': [[(.08, .38), (.92, .38)], [(.3, .12), (.3, .62)], [(.68, .12), (.68, .55), (.45, .92)]],
    'シ': [[(.15, .18), (.32, .3)], [(.12, .45), (.3, .57)], [(.15, .9), (.55, .72), (.88, .25)]],
    'ス': [[(.18, .18), (.8, .18), (.55, .55), (.15, .9)], [(.5, .6), (.88, .9)]],
    'ツ': [[(.15, .25), (.25, .45)], [(.42, .2), (.5, .4)], [(.85, .22), (.6, .7), (.3, .92)]],
    'テ': [[(.25, .12), (.75, .12)], [(.1, .38), (.9, .38)], [(.5, .38), (.48, .65), (.3, .92)]],
    'ト': [[(.38, .08), (.38, .95)], [(.4, .42), (.78, .62)]],
    'ネ': [[(.45, .04), (.5, .18)], [(.15, .28), (.82, .28), (.18, .72)], [(.5, .45), (.5, .96)], [(.62, .6), (.85, .75)]],
    'ハ': [[(.36, .26), (.12, .86)], [(.6, .26), (.9, .86)]],
    'フ': [[(.14, .22), (.84, .22), (.74, .6), (.32, .92)]],
    'ヘ': [[(.06, .62), (.35, .32), (.94, .78)]],
    'マ': [[(.12, .2), (.88, .2), (.55, .62)], [(.35, .5), (.62, .86)]],
    'ミ': [[(.25, .14), (.75, .28)], [(.28, .45), (.7, .57)], [(.2, .72), (.8, .9)]],
    'メ': [[(.78, .12), (.2, .9)], [(.3, .4), (.82, .76)]],
    'ユ': [[(.2, .3), (.75, .3), (.75, .85)], [(.08, .85), (.92, .85)]],
    'ラ': [[(.24, .14), (.76, .14)], [(.14, .38), (.84, .38), (.74, .66), (.34, .94)]],
    'ル': [[(.32, .12), (.3, .6), (.1, .92)], [(.6, .1), (.6, .9), (.92, .6)]],
    'ロ': [[(.18, .18), (.82, .18), (.82, .82), (.18, .82), (.18, .18)]],
    'ワ': [[(.15, .2), (.15, .45)], [(.15, .2), (.85, .2), (.75, .6), (.38, .93)]],
    'ン': [[(.14, .22), (.32, .38)], [(.14, .88), (.56, .7), (.9, .2)]],
    'ー': [[(.08, .5), (.92, .5)]],
}
for base, (full, mark) in {'ガ': ('カ', DAK), 'グ': ('ク', DAK), 'ズ': ('ス', DAK), 'デ': ('テ', DAK), 'ド': ('ト', DAK), 'バ': ('ハ', DAK),
                           'ブ': ('フ', DAK), 'パ': ('ハ', [HAN])}.items():
    K[base] = K[full] + mark
SMALL = {'ェ': 'エ', 'ィ': 'イ', 'ッ': 'ツ', 'ュ': 'ユ'}
GRASS = [[(.08, .14), (.92, .14)], [(.32, .02), (.32, .26)], [(.68, .02), (.68, .26)]]     # 艹 (top band)


def _band(strokes, x0, y0, x1, y1):
    return [('o', x0 + (x1 - x0) * st[1], y0 + (y1 - y0) * st[2], st[3] * min(x1 - x0, y1 - y0)) if st[0] == 'o'
            else [(x0 + (x1 - x0) * x, y0 + (y1 - y0) * y) for x, y in st] for st in strokes]


H = {   # hanzi
    '小': [[(.5, .05), (.5, .88), (.42, .8)], [(.28, .35), (.12, .68)], [(.72, .35), (.88, .68)]],
    '大': [[(.08, .38), (.92, .38)], [(.5, .06), (.5, .4), (.12, .94)], [(.52, .44), (.9, .94)]],
    '中': [[(.18, .3), (.82, .3), (.82, .66), (.18, .66), (.18, .3)], [(.5, .06), (.5, .96)]],
    '王': [[(.15, .15), (.85, .15)], [(.2, .5), (.8, .5)], [(.08, .88), (.92, .88)], [(.5, .15), (.5, .88)]],
    '子': [[(.2, .12), (.78, .12), (.5, .38)], [(.5, .38), (.5, .92), (.38, .85)], [(.08, .52), (.92, .52)]],
    '记': [[(.12, .12), (.24, .24)], [(.04, .42), (.2, .42), (.2, .86), (.3, .76)],
          [(.36, .2), (.86, .2), (.86, .5), (.4, .5), (.4, .86), (.94, .86), (.94, .72)]],
    '吃': [[(.04, .35), (.34, .35), (.34, .7), (.04, .7), (.04, .35)], [(.55, .08), (.45, .28)], [(.5, .22), (.92, .22)],
          [(.48, .42), (.85, .42), (.55, .7), (.55, .9), (.95, .9), (.95, .78)]],
    '包': [[(.35, .05), (.15, .35)], [(.28, .22), (.85, .22), (.85, .7), (.75, .65)], [(.35, .38), (.65, .38), (.65, .58), (.35, .58), (.35, .85), (.92, .85), (.92, .72)]],
    '药': GRASS + [[(.25, .35), (.1, .55), (.3, .55), (.12, .78)], [(.05, .93), (.35, .85)], [(.6, .35), (.48, .55)],
                    [(.55, .45), (.9, .45), (.88, .95), (.78, .9)], [(.62, .62), (.72, .74)]],
    '书': [[(.15, .25), (.82, .25), (.82, .5), (.1, .5)], [(.5, .05), (.5, .95)], [(.66, .62), (.8, .76)]],
    '店': [[(.5, .02), (.55, .1)], [(.15, .15), (.92, .15)], [(.2, .15), (.2, .6), (.05, .95)], [(.55, .25), (.55, .55)], [(.55, .4), (.85, .4)],
          [(.35, .6), (.85, .6), (.85, .92), (.35, .92), (.35, .6)]],
    '米': [[(.08, .5), (.92, .5)], [(.5, .05), (.5, .95)], [(.25, .2), (.35, .38)], [(.75, .2), (.65, .38)], [(.48, .52), (.12, .88)], [(.52, .52), (.88, .88)]],
    '衣': [[(.5, .02), (.55, .12)], [(.08, .2), (.92, .2)], [(.45, .2), (.12, .6)], [(.3, .45), (.3, .95), (.45, .85)], [(.45, .45), (.9, .95)], [(.85, .4), (.6, .6)]],
    '美': [[(.3, .04), (.38, .14)], [(.7, .04), (.62, .14)], [(.15, .2), (.85, .2)], [(.2, .35), (.8, .35)], [(.1, .5), (.9, .5)], [(.5, .2), (.5, .5)],
          [(.08, .68), (.92, .68)], [(.5, .5), (.15, .95)], [(.52, .7), (.9, .95)]],
    '发': [[(.15, .1), (.12, .35)], [(.08, .35), (.92, .35)], [(.6, .05), (.45, .35), (.15, .9)], [(.42, .55), (.8, .55), (.3, .92)], [(.5, .65), (.9, .92)],
          [(.75, .12), (.85, .22)]],
    '花': GRASS + [[(.3, .32), (.1, .62)], [(.22, .48), (.22, .95)], [(.85, .38), (.5, .62)], [(.58, .32), (.58, .88), (.95, .88), (.95, .75)]],
    '五': [[(.12, .1), (.88, .1)], [(.45, .1), (.35, .88)], [(.2, .45), (.78, .45), (.72, .88)], [(.05, .88), (.95, .88)]],
    '金': [[(.5, .03), (.08, .42)], [(.5, .03), (.92, .42)], [(.25, .45), (.75, .45)], [(.15, .62), (.85, .62)], [(.5, .45), (.5, .9)], [(.3, .7), (.38, .82)],
          [(.7, .7), (.62, .82)], [(.05, .92), (.95, .92)]],
    '酒': [[(.08, .12), (.18, .2)], [(.05, .4), (.15, .48)], [(.05, .92), (.2, .6)], [(.3, .1), (.95, .1)], [(.33, .28), (.92, .28), (.92, .92), (.33, .92), (.33, .28)],
          [(.52, .1), (.5, .5), (.38, .6)], [(.72, .1), (.72, .6)], [(.33, .72), (.92, .72)]],
    '肉': [[(.15, .25), (.15, .95)], [(.15, .25), (.85, .25), (.85, .95), (.75, .9)], [(.5, .05), (.5, .4), (.25, .6)], [(.5, .4), (.75, .6)],
          [(.5, .62), (.3, .85)], [(.5, .62), (.72, .85)]],
    '电': [[(.2, .25), (.8, .25), (.8, .7), (.2, .7), (.2, .25)], [(.2, .48), (.8, .48)], [(.5, .05), (.5, .85), (.95, .85), (.95, .72)]],
    '市': [[(.45, .02), (.52, .12)], [(.08, .2), (.92, .2)], [(.2, .35), (.2, .8)], [(.2, .35), (.8, .35), (.8, .75), (.7, .7)], [(.5, .2), (.5, .98)]],
    '场': [[(.05, .38), (.35, .38)], [(.2, .15), (.2, .8)], [(.02, .86), (.38, .76)], [(.45, .15), (.85, .15), (.62, .35)],
          [(.48, .38), (.92, .38), (.9, .92), (.8, .88)], [(.65, .45), (.48, .75)], [(.8, .45), (.62, .85)]],
}
H['木'] = [[(.08, .32), (.92, .32)], [(.5, .06), (.5, .96)], [(.48, .34), (.1, .8)], [(.52, .34), (.9, .8)]]
H['李'] = _band(H['木'], .05, 0, .95, .5) + _band(H['子'], .1, .45, .9, 1.0)

JL = {  # Hangul consonants (jamo box)
    'ㄱ': [[(.1, .15), (.85, .15), (.8, .9)]], 'ㄴ': [[(.15, .1), (.15, .85), (.9, .85)]], 'ㄷ': [[(.85, .15), (.15, .15), (.15, .85), (.9, .85)]],
    'ㄹ': [[(.12, .12), (.85, .12), (.85, .45), (.15, .45), (.15, .85), (.9, .85)]], 'ㅁ': [[(.15, .15), (.85, .15), (.85, .85), (.15, .85), (.15, .15)]],
    'ㅂ': [[(.15, .1), (.15, .88), (.85, .88), (.85, .1)], [(.15, .48), (.85, .48)]], 'ㅅ': [[(.5, .1), (.12, .88)], [(.48, .42), (.88, .88)]],
    'ㅇ': [('o', .5, .5, .36)], 'ㅈ': [[(.12, .15), (.85, .15), (.15, .88)], [(.45, .45), (.88, .88)]],
    'ㅊ': [[(.42, .0), (.58, .08)], [(.12, .25), (.85, .25), (.15, .92)], [(.45, .55), (.88, .92)]],
    'ㅋ': [[(.1, .15), (.85, .15), (.8, .9)], [(.15, .5), (.82, .5)]], 'ㅌ': [[(.85, .12), (.15, .12), (.15, .88), (.9, .88)], [(.15, .5), (.82, .5)]],
    'ㅍ': [[(.1, .15), (.9, .15)], [(.32, .15), (.32, .85)], [(.68, .15), (.68, .85)], [(.08, .85), (.92, .85)]],
    'ㅎ': [[(.42, .02), (.58, .1)], [(.15, .22), (.85, .22)], ('o', .5, .62, .26)],
}
JL['ㄲ'] = _band(JL['ㄱ'], 0, 0, .52, 1) + _band(JL['ㄱ'], .48, 0, 1, 1)
JL['ㅃ'] = _band(JL['ㅂ'], 0, 0, .52, 1) + _band(JL['ㅂ'], .48, 0, 1, 1)
JV = {  # vowels; 'v' = right of the initial, 'h' = below it
    'ㅏ': ('v', [[(.4, .05), (.4, .95)], [(.4, .5), (.78, .5)]]), 'ㅑ': ('v', [[(.4, .05), (.4, .95)], [(.4, .38), (.78, .38)], [(.4, .62), (.78, .62)]]),
    'ㅓ': ('v', [[(.6, .05), (.6, .95)], [(.22, .5), (.6, .5)]]), 'ㅕ': ('v', [[(.6, .05), (.6, .95)], [(.22, .38), (.6, .38)], [(.22, .62), (.6, .62)]]),
    'ㅣ': ('v', [[(.5, .05), (.5, .95)]]), 'ㅔ': ('v', [[(.35, .15), (.35, .85)], [(.08, .5), (.35, .5)], [(.75, .05), (.75, .95)]]),
    'ㅐ': ('v', [[(.35, .15), (.35, .85)], [(.35, .5), (.6, .5)], [(.75, .05), (.75, .95)]]),
    'ㅗ': ('h', [[(.5, .15), (.5, .55)], [(.05, .6), (.95, .6)]]), 'ㅛ': ('h', [[(.35, .15), (.35, .55)], [(.65, .15), (.65, .55)], [(.05, .6), (.95, .6)]]),
    'ㅜ': ('h', [[(.05, .35), (.95, .35)], [(.5, .4), (.5, .85)]]), 'ㅠ': ('h', [[(.05, .35), (.95, .35)], [(.35, .4), (.35, .85)], [(.65, .4), (.65, .85)]]),
    'ㅡ': ('h', [[(.05, .5), (.95, .5)]]),
}
LEAD = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ'
VOW = 'ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ'
TAIL = ['', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ', 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ',
        'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ']


def hangul(ch):
    i = ord(ch) - 0xAC00
    lead, vow, tail = LEAD[i // 588], VOW[(i % 588) // 28], TAIL[i % 28]
    kind, vs = JV[vow]
    hu = .6 if tail else 1.0
    out = []
    if kind == 'v':
        out += _band(JL[lead], .02, .04 * hu, .56, .96 * hu) + _band(vs, .5, 0, 1, hu)
    else:
        out += _band(JL[lead], .15, 0, .85, .5 * hu) + _band(vs, 0, .42 * hu, 1, hu)
    if tail:
        out += _band(JL[tail], .12, .64, .88, 1.0)
    return out


def strokes_of(ch):
    if ch in K:
        return K[ch], 1.0
    if ch in SMALL:
        return K[SMALL[ch]], .62
    if ch in H:
        return H[ch], 1.0
    if 0xAC00 <= ord(ch) <= 0xD7A3:
        return hangul(ch), 1.0
    raise KeyError(ch)


def stroke_word(d, word, x, y, s, fill, vertical=False):
    w = max(3, int(s * .075))
    for k, ch in enumerate(word):
        ox, oy = (x, y + k * s * 1.06) if vertical else (x + k * s * 1.06, y)
        if ch == 'ー' and vertical:
            strokes, sc = [[(.5, .1), (.5, .9)]], 1.0
        else:
            strokes, sc = strokes_of(ch)
        ss = s * sc
        ox2, oy2 = ox + (s - ss) / 2, oy + (s - ss) * .8
        for st in strokes:
            if st[0] == 'o':
                _, cx, cy, r = st
                d.ellipse([ox2 + (cx - r) * ss, oy2 + (cy - r) * ss, ox2 + (cx + r) * ss, oy2 + (cy + r) * ss], outline=fill, width=max(2, int(w * .8)))
                continue
            pts = [(ox2 + px * ss, oy2 + py * ss) for px, py in st]
            d.line(pts, fill=fill, width=w, joint='curve')
            for px, py in pts[:1] + pts[-1:]:
                d.ellipse([px - w / 2, py - w / 2, px + w / 2, py + w / 2], fill=fill)


# ------------------------------------------------------------------------------------------------ Arabic shaping
RIGHT_ONLY = set('اأإآدذرزوؤةىء')


def _form(ch, f):
    try:
        return unicodedata.lookup(f'{unicodedata.name(ch)} {f} FORM')
    except KeyError:
        return None


def arabic_visual(word):
    """Contextual joining with presentation forms, returned in visual (left-to-right) order."""
    out = []
    for i, ch in enumerate(word):
        prev = word[i - 1] if i else None
        nxt = word[i + 1] if i + 1 < len(word) else None
        jp = prev is not None and prev not in RIGHT_ONLY and prev != ' '
        jn = nxt is not None and ch not in RIGHT_ONLY and nxt != ' '
        f = 'MEDIAL' if jp and jn else 'FINAL' if jp else 'INITIAL' if jn else 'ISOLATED'
        out.append(_form(ch, f) or _form(ch, 'ISOLATED') or ch)
    return ''.join(reversed(out))


# ------------------------------------------------------------------------------------------------ atlas
COLS, ROWS, CW, CH = 8, 32, 512, 128


def _font(name, px):
    from matplotlib import font_manager
    return ImageFont.truetype(font_manager.findfont(name), int(px))


def glyph_atlas(path):
    im = Image.new('RGBA', (COLS * CW, ROWS * CH), (255, 255, 255, 0))
    white = (255, 255, 255, 255)
    fonts = ['DejaVu Sans:bold', 'DejaVu Serif:bold', 'DejaVu Sans:bold', 'DejaVu Sans Mono:bold']

    def put(idx, tile):
        im.paste(tile, ((idx % COLS) * CW, (idx // COLS) * CH))
    for b, block in enumerate(BLOCKS):
        for c, word in enumerate(WORDS[block]):
            idx = b * 16 + c
            tile = Image.new('RGBA', (CW, CH), (255, 255, 255, 0)); d = ImageDraw.Draw(tile)
            if block in VERTICAL:
                n = len(word); s = min(CH * .7, CW * .9 / (n * 1.06))
                stroke_word(d, word, (CW - n * s * 1.06 + s * .06) / 2, (CH - s) / 2, s, white)
                put(idx, tile)
                tall = Image.new('RGBA', (CH, CW), (255, 255, 255, 0)); dt = ImageDraw.Draw(tall)
                s = min(CH * .72, CW * .9 / (n * 1.06))
                stroke_word(dt, word, (CH - s) / 2, (CW - n * s * 1.06 + s * .06) / 2, s, white, vertical=True)
                put(VERTICAL[block] * 16 + c, tall.rotate(90, expand=True))
                continue
            text = arabic_visual(word) if block == 'ar' else word
            fname = 'DejaVu Sans:bold' if block == 'ar' else fonts[(b + c) % len(fonts)]
            px = CH * .62; f = _font(fname, px)
            while d.textlength(text, font=f) > CW * .88 and px > 12:
                px *= .94; f = _font(fname, px)
            d.text((CW / 2, CH * .52), text, font=f, fill=white, anchor='mm')
            put(idx, tile)
    im.save(path)
