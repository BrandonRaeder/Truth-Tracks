"""MIT. Street furniture v1: catalogue, regional styles and sign-face cells (pure data + functions, no I/O).

Shared by tools/prepare_street_furniture_v1.py (placement), tools/street_furniture_v1_blender.py (procedural meshes),
tools/street_furniture_atlas_v1.py (procedural sign / fascia faces) and tools/author_street_furniture_v1.py (UE import).

Regional styles are documented priors keyed by country (Natural Earth admin-0 via tools/country_lookup_v1.py) and UN
subregion, never by place: sign convention (Vienna Convention, MUTCD, Japan), stop-sign legend, hydrant type, post-box
form and colour, bin / bollard / cabinet families, vending / newspaper boxes, tactile paving, parked two-wheeler mix,
overhead distribution lines. Every face and mesh is original procedural work (no logos, no brands, no real shop names).
"""
import hashlib
import math

VERSION = 'street_furniture_v1'

# ------------------------------------------------------------------------------------------------- meshes
# name -> (footprint radius m for clearance / crowd obstacle, cull distance m, casts shadow, family)
MESHES = {
    'sign_post': (.04, 450, True, 'pole'), 'sign_post_square': (.04, 450, True, 'pole'),
    'sign_octagon': (.05, 450, True, 'plate'), 'sign_triangle': (.05, 450, True, 'plate'), 'sign_triangle_down': (.05, 450, True, 'plate'),
    'sign_circle': (.05, 450, True, 'plate'), 'sign_square': (.05, 450, True, 'plate'), 'sign_diamond': (.05, 450, True, 'plate'),
    'sign_blade': (.05, 300, True, 'plate'), 'sign_wall_plate': (.02, 250, False, 'plate'),
    'bin_post': (.25, 300, True, 'box'), 'bin_drum': (.32, 300, True, 'box'), 'bin_box': (.35, 300, True, 'box'),
    'recycle_pair': (.45, 300, True, 'box'),
    'bollard_steel': (.08, 250, True, 'pole'), 'bollard_cast': (.12, 250, True, 'pole'), 'bollard_stone': (.2, 250, True, 'pole'),
    'bollard_concrete': (.18, 250, True, 'pole'),
    'bike_hoop': (.45, 250, True, 'rack'), 'bike_rail': (.6, 250, True, 'rack'),
    'hydrant_us': (.25, 250, True, 'box'), 'hydrant_eu': (.2, 250, True, 'box'),
    'postbox_us': (.35, 300, True, 'box'), 'postbox_pillar': (.3, 300, True, 'box'), 'postbox_post': (.25, 300, True, 'box'),
    'meter_single': (.12, 250, True, 'pole'), 'paystation': (.3, 300, True, 'box'),
    'shelter': (1.9, 600, True, 'shelter'),
    'newsbox': (.33, 250, True, 'box'), 'vending': (.6, 350, True, 'box'),
    'planter_box': (.7, 300, True, 'box'), 'planter_round': (.45, 300, True, 'box'),
    'cabinet': (.55, 350, True, 'box'), 'cabinet_small': (.35, 300, True, 'box'),
    'drain_grate': (0., 150, False, 'flat'), 'tree_grate': (0., 200, False, 'flat'), 'tactile_warn': (0., 150, False, 'flat'),
    'tactile_guide': (0., 150, False, 'flat'), 'valve_cover': (0., 120, False, 'flat'), 'utility_lid': (0., 150, False, 'flat'),
    'fascia': (0., 500, True, 'facade'), 'blade_sign': (0., 450, True, 'facade'),
    'pole_concrete': (.18, 1200, True, 'pole'), 'pole_wood': (.16, 1200, True, 'pole'), 'transformer': (0., 700, True, 'box'),
    'crossarm': (0., 900, True, 'pole'),
    'bicycle': (.3, 250, True, 'vehicle'), 'scooter': (.45, 300, True, 'vehicle'),
}
# Slot convention of every mesh: slot 'main' = per-instance colour CD[0..2]; 'trim' = CD[3..5]; 'face' = atlas cell CD[6]
# (sign faces / fascia glyphs, glyph colour = trim); fixed materials: 'galv', 'iron', 'concrete', 'glass', 'rubber', 'soil',
# 'plant', 'panel' (emissive advertising / vending front, colour = trim).
CUSTOM_DATA = ['main_r', 'main_g', 'main_b', 'trim_r', 'trim_g', 'trim_b', 'face_cell']

# ------------------------------------------------------------------------------------------------- sign cells (8 x 8)
ATLAS_GRID = 8
SPEEDS = {'vienna': (10, 20, 30, 40, 50, 60, 70, 80, 90, 100), 'mutcd': (15, 20, 25, 30, 35, 40, 45, 50, 55, 65),
          'japan': (20, 30, 40, 50, 60)}
_CELLS = []
for conv in ('vienna', 'mutcd', 'japan'):
    for face in ('stop', 'yield', 'no_entry', 'one_way_left', 'one_way_right', 'parking', 'no_parking', 'ped_crossing',
                 'bus_stop', 'priority_road', 'hydrant_marker', 'street_name'):
        if conv == 'mutcd' and face in ('priority_road', 'hydrant_marker'):
            continue
        if conv == 'japan' and face in ('priority_road', 'yield'):
            continue
        _CELLS.append(f'{conv}:{face}')
    for v in SPEEDS[conv]:
        _CELLS.append(f'{conv}:speed_{v}')
_CELLS += ['vienna:stop_alto', 'vienna:stop_pare', 'mutcd:stop_alto', 'ad_panel', 'blank_white']
assert len(_CELLS) <= ATLAS_GRID * ATLAS_GRID, len(_CELLS)
CELLS = {name: i for i, name in enumerate(_CELLS)}
# plate shape per face (mesh) and nominal size (width, height m) per convention
SHAPES = {'stop': 'sign_octagon', 'stop_alto': 'sign_octagon', 'stop_pare': 'sign_octagon', 'yield': 'sign_triangle_down',
          'no_entry': 'sign_circle', 'one_way_left': 'sign_square', 'one_way_right': 'sign_square', 'parking': 'sign_square',
          'no_parking': 'sign_circle', 'ped_crossing': 'sign_square', 'bus_stop': 'sign_square', 'priority_road': 'sign_diamond',
          'hydrant_marker': 'sign_square', 'street_name': 'sign_blade', 'speed': 'sign_circle'}


def sign_shape(conv, face):
    base = face.split('_')[0] if face.startswith('speed_') else face
    if face.startswith('speed_'):
        return ('sign_square', (.61, .76)) if conv == 'mutcd' else ('sign_circle', (.6, .6))
    shape = SHAPES.get(base, 'sign_square')
    if conv == 'japan' and face == 'stop':
        shape = 'sign_triangle_down'
    if conv == 'mutcd':
        size = {'sign_octagon': (.76, .76), 'sign_triangle_down': (.9, .78), 'sign_circle': (.76, .76), 'sign_diamond': (.76, .76),
                'sign_blade': (.9, .2)}.get(shape, (.61, .76))
        if face.startswith('one_way'):
            size = (.9, .3)
        if face == 'ped_crossing':
            shape, size = 'sign_diamond', (.76, .76)
        return shape, size
    size = {'sign_octagon': (.6, .6), 'sign_triangle_down': (.7, .61), 'sign_circle': (.6, .6), 'sign_diamond': (.6, .6),
            'sign_blade': (.7, .17)}.get(shape, (.6, .6))
    if face.startswith('one_way'):
        size = (.6, .3) if conv == 'vienna' else (.6, .3)
    if face == 'hydrant_marker':
        size = (.25, .2) if conv == 'vienna' else (.3, .3)
        if conv == 'japan':
            shape = 'sign_circle'
    if face == 'bus_stop' and conv == 'japan':
        shape, size = 'sign_circle', (.5, .5)
    return shape, size


def cell(conv, face):
    key = f'{conv}:{face}'
    if key in CELLS:
        return CELLS[key]
    return CELLS.get(f'vienna:{face}', CELLS['blank_white'])


def speed_face(conv, kmh=None, mph=None):
    """Nearest available speed cell for a mapped maxspeed (km/h, or mph for MUTCD countries)."""
    opts = SPEEDS[conv]
    v = mph if conv == 'mutcd' else kmh
    if v is None:
        return None
    best = min(opts, key=lambda o: abs(o - v))
    return f'speed_{best}' if abs(best - v) <= 5 else None


# ------------------------------------------------------------------------------------------------- regions
MUTCD = {'US', 'CA', 'MX', 'PR', 'GU', 'VI', 'AS', 'MP', 'GT', 'HN', 'SV', 'NI', 'CR', 'PA'}
ALTO = {'MX', 'GT', 'HN', 'SV', 'NI', 'CR', 'PA', 'DO', 'CU', 'VE', 'EC', 'BO', 'PY', 'PR'}
PARE = {'BR', 'CO', 'PE', 'AR', 'CL', 'UY'}
LEFT_HAND = {'GB', 'IE', 'JP', 'AU', 'NZ', 'IN', 'PK', 'BD', 'LK', 'NP', 'TH', 'MY', 'SG', 'ID', 'HK', 'MO', 'ZA', 'KE', 'UG',
             'TZ', 'ZM', 'ZW', 'MW', 'MZ', 'BW', 'NA', 'SZ', 'LS', 'MU', 'SC', 'MT', 'CY', 'JM', 'TT', 'BS', 'BB', 'GY', 'SR',
             'BN', 'TL', 'BT', 'FJ', 'PG', 'WS', 'TO'}
HYDRANT_PILLAR = {'US': 1., 'CA': 1., 'MX': .8, 'PR': 1., 'FR': .8, 'IT': .55, 'ES': .4, 'PT': .5, 'BE': .5, 'AT': .5, 'CH': .6,
                  'CZ': .6, 'SK': .6, 'PL': .6, 'HU': .6, 'RO': .5, 'BG': .5, 'GR': .5, 'HR': .5, 'SI': .5, 'RS': .5, 'RU': .4,
                  'UA': .4, 'BY': .4, 'TR': .6, 'IL': .7, 'CN': .8, 'KR': .6, 'TW': .7, 'BR': .6, 'AR': .5, 'CL': .7,
                  'DE': .2, 'NL': .05, 'DK': .1, 'SE': .1, 'NO': .2, 'FI': .1, 'GB': 0., 'IE': 0., 'JP': 0., 'AU': 0.,
                  'NZ': 0., 'HK': .3, 'SG': .8, 'IN': .2}
POSTBOX = {  # form, main colour (linear), trim
    'US': ('postbox_us', (.012, .035, .16), (.012, .035, .16)), 'CA': ('postbox_us', (.42, .02, .015), (.42, .02, .015)),
    'GB': ('postbox_pillar', (.42, .015, .012), (.01, .01, .01)), 'MT': ('postbox_pillar', (.42, .015, .012), (.01, .01, .01)),
    'CY': ('postbox_pillar', (.5, .3, .02), (.01, .01, .01)), 'IN': ('postbox_pillar', (.42, .015, .012), (.01, .01, .01)),
    'MY': ('postbox_pillar', (.42, .015, .012), (.01, .01, .01)), 'IE': ('postbox_pillar', (.015, .12, .045), (.015, .12, .045)),
    'HK': ('postbox_pillar', (.015, .12, .045), (.015, .12, .045)), 'JP': ('postbox_pillar', (.45, .02, .015), (.45, .02, .015)),
    'PT': ('postbox_pillar', (.42, .015, .012), (.42, .015, .012)), 'KR': ('postbox_post', (.45, .02, .015), (.45, .02, .015)),
    'DE': ('postbox_post', (.72, .5, .0), (.02, .02, .02)), 'AT': ('postbox_post', (.72, .5, .0), (.02, .02, .02)),
    'CH': ('postbox_post', (.72, .5, .0), (.02, .02, .02)), 'FR': ('postbox_post', (.72, .5, .0), (.08, .1, .25)),
    'ES': ('postbox_post', (.72, .5, .0), (.72, .5, .0)), 'GR': ('postbox_post', (.72, .5, .0), (.08, .1, .25)),
    'SE': ('postbox_post', (.72, .5, .0), (.04, .1, .4)), 'BR': ('postbox_post', (.72, .5, .0), (.04, .1, .4)),
    'NL': ('postbox_post', (.75, .2, .0), (.75, .2, .0)), 'CZ': ('postbox_post', (.75, .25, .0), (.75, .25, .0)),
    'RU': ('postbox_post', (.04, .1, .35), (.04, .1, .35)), 'CN': ('postbox_post', (.02, .2, .06), (.02, .2, .06)),
    'TW': ('postbox_post', (.02, .2, .06), (.42, .02, .015)),
}
POSTBOX_DEFAULT = ('postbox_post', (.42, .02, .015), (.42, .02, .015))
BIN = {'US': 'bin_drum', 'CA': 'bin_drum', 'GB': 'bin_drum', 'IE': 'bin_drum', 'AU': 'bin_drum', 'NZ': 'bin_drum',
       'JP': 'recycle_pair', 'CN': 'bin_box', 'KR': 'bin_box', 'TW': 'bin_box', 'HK': 'bin_box', 'SG': 'bin_box'}
# Public-bin prior per km of commercial / ordinary street (JP: almost none away from vending machines).
BIN_DENSITY = {'JP': (0., 0.)}
VENDING_DENSITY = {'JP': 9., 'KR': 1.5, 'TW': 1.5}           # vending machines per km of commercial frontage (prior)
NEWSBOX = {'US', 'CA'}
TACTILE_GUIDE = {'JP', 'CN', 'KR', 'TW', 'HK'}             # continuous guide strips along sidewalks
TACTILE_COLOUR = {'JP': (.62, .45, .02), 'CN': (.62, .45, .02), 'KR': (.62, .45, .02), 'TW': (.62, .45, .02), 'HK': (.62, .45, .02),
                  'US': (.55, .38, .03), 'CA': (.55, .38, .03), 'AU': (.55, .38, .03), 'NZ': (.55, .38, .03),
                  'GB': (.42, .3, .25)}
TACTILE_DEFAULT = (.42, .42, .4)
# Overhead low-voltage / telecom distribution on ordinary streets (share of street length; documented prior).
OVERHEAD = {'JP': .85, 'KR': .6, 'TW': .7, 'TH': .8, 'VN': .85, 'PH': .85, 'ID': .7, 'MY': .5, 'IN': .7, 'BD': .8, 'PK': .7,
            'LK': .7, 'NP': .8, 'CN': .3, 'BR': .75, 'MX': .7, 'PE': .7, 'CO': .7, 'AR': .55, 'CL': .65, 'US': .35, 'CA': .3,
            'AU': .45, 'NZ': .35, 'KE': .45, 'ZA': .3, 'NG': .5, 'EG': .3}
POLE_STYLE = {'JP': 'pole_concrete', 'KR': 'pole_concrete', 'TW': 'pole_concrete', 'TH': 'pole_concrete', 'VN': 'pole_concrete',
              'PH': 'pole_concrete', 'ID': 'pole_concrete', 'MY': 'pole_concrete', 'CN': 'pole_concrete', 'IN': 'pole_concrete',
              'BR': 'pole_concrete', 'MX': 'pole_concrete', 'PE': 'pole_concrete', 'CO': 'pole_concrete', 'AR': 'pole_concrete',
              'CL': 'pole_concrete', 'EG': 'pole_concrete'}
# Parked two-wheelers: (bicycles per rack-place occupancy, frontage bicycle clusters per km, scooter share)
TWO_WHEEL = {'NL': (.85, 6., .05), 'DK': (.8, 5., .03), 'JP': (.75, 14., .12), 'CN': (.6, 8., .45), 'DE': (.6, 2., .05),
             'BE': (.55, 2., .05), 'SE': (.5, 2., .03), 'FI': (.5, 1.5, .02), 'AT': (.55, 2., .08), 'CH': (.55, 2., .08),
             'IT': (.4, 1., .55), 'ES': (.3, .5, .45), 'PT': (.25, .5, .4), 'GR': (.25, .5, .6), 'FR': (.45, 1., .3),
             'TW': (.5, 4., .85), 'VN': (.3, 3., .95), 'TH': (.3, 2., .9), 'ID': (.25, 2., .95), 'MY': (.25, 1., .8),
             'IN': (.3, 2., .85), 'KR': (.45, 2., .3), 'US': (.35, .2, .05), 'CA': (.35, .2, .05), 'GB': (.45, .5, .08)}
TWO_WHEEL_DEFAULT = (.35, .5, .2)


def _h(*key):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, key)).encode()).digest()[:8], 'little') / 2 ** 64


def region_style(lat, lon):
    """Regional style record for a scene origin (documented priors; country from Natural Earth)."""
    try:
        from country_lookup_v1 import country_info
        info = country_info(lat, lon) or {}
    except (ImportError, OSError, ValueError):
        info = {}
    cc = info.get('iso_a2'); sub = info.get('subregion') or ''
    conv = 'japan' if cc == 'JP' else ('mutcd' if cc in MUTCD else 'vienna')
    stop = 'stop_alto' if cc in ALTO else ('stop_pare' if cc in PARE else 'stop')
    europe = (info.get('continent') == 'Europe')
    old_fabric_bollard = 'bollard_stone' if cc in ('IT', 'ES', 'PT', 'GR', 'HR', 'MT') else ('bollard_cast' if cc in ('GB', 'IE', 'FR', 'BE', 'NL', 'CZ', 'AT', 'DE', 'DK', 'SE') else 'bollard_steel')
    bollard = 'bollard_concrete' if cc in ('US', 'CA', 'AU', 'NZ', 'MX') else 'bollard_steel'
    pb = POSTBOX.get(cc, POSTBOX_DEFAULT)
    hydrant_pillar = HYDRANT_PILLAR.get(cc, .5 if europe else .4)
    if cc in ('US', 'CA', 'MX', 'PR'):
        hydrant_mesh = 'hydrant_us'
    else:
        hydrant_mesh = 'hydrant_eu'
    cabinet = {'US': (.32, .34, .27), 'CA': (.32, .34, .27), 'JP': (.55, .56, .53), 'DE': (.36, .37, .34), 'AT': (.36, .37, .34),
               'IT': (.42, .4, .34), 'FR': (.3, .32, .28), 'GB': (.04, .1, .06)}.get(cc, (.38, .39, .36))
    bin_main = {'US': (.012, .03, .016), 'GB': (.01, .01, .01), 'IT': (.05, .07, .06), 'DE': (.08, .09, .08), 'FR': (.02, .07, .03),
                'JP': (.4, .42, .42)}.get(cc, (.035, .05, .04))
    tw = TWO_WHEEL.get(cc, TWO_WHEEL_DEFAULT)
    return dict(country=cc, subregion=sub, continent=info.get('continent'), country_method=info.get('method'),
                sign_convention=conv, stop_face=stop if conv != 'japan' else 'stop',
                sign_post='sign_post_square' if cc in ('US', 'CA') else 'sign_post',
                driving_side='left' if cc in LEFT_HAND else 'right',
                hydrant=dict(mesh=hydrant_mesh, pillar_share=hydrant_pillar,
                             per_km=8. if cc in ('US', 'CA') else (5. if hydrant_pillar >= .5 else 4.),
                             colours=([(.62, .4, .02), (.42, .02, .015), (.5, .5, .48)] if cc in ('US', 'CA') else
                                      [(.45, .025, .02)] if cc not in ('ES', 'BR') else [(.45, .025, .02), (.62, .4, .02)])),
                postbox=dict(mesh=pb[0], main=pb[1], trim=pb[2]),
                bin=dict(mesh=BIN.get(cc, 'bin_post'), main=bin_main, per_km=BIN_DENSITY.get(cc, (9., 3.))),
                bollard=dict(ordinary=bollard, historic=old_fabric_bollard, corner_prior=.5 if europe else .1),
                cabinet=dict(main=cabinet), vending_per_km=VENDING_DENSITY.get(cc, 0.), newsbox=cc in NEWSBOX,
                tactile=dict(guide=cc in TACTILE_GUIDE, colour=TACTILE_COLOUR.get(cc, TACTILE_DEFAULT)),
                overhead=dict(share=OVERHEAD.get(cc, 0. if europe else .2), pole=POLE_STYLE.get(cc, 'pole_wood')),
                two_wheel=dict(rack_occupancy=tw[0], frontage_clusters_per_km=tw[1], scooter_share=tw[2]),
                parking_meter='meter_single' if cc in ('US', 'CA') else 'paystation',
                fascia_script='cjk' if cc in ('JP', 'CN', 'KR', 'TW', 'HK', 'MO') else 'latin',
                blade_signs=1. if cc in ('JP', 'CN', 'KR', 'TW', 'HK') else (.25 if europe else .15),
                street_name='sparse' if cc in ('JP', 'CN', 'KR', 'TW') else ('wall' if (europe and cc not in ('DE', 'NL', 'DK', 'SE', 'NO', 'FI')) else 'blade'),
                source='tools/street_furniture_v1.py region_style: Natural Earth admin-0 country + documented per-country priors '
                       '(sign convention, hydrant / post-box forms, densities); not surveyed street inventories')


def hsv_jitter(rgb, key, amount=.08):
    r = _h(key, 'j')
    f = 1. - amount + 2 * amount * r
    return tuple(round(min(1., max(0., c * f)), 4) for c in rgb)
