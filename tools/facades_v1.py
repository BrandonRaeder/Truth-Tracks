"""MIT. Facades v1 (pure functions): per-building window / trim / articulation / rooftop equipment style from OSM tags,
region, era (start_date or inferred), typology, storeys and wall material; placements of attached pieces in scene ENU.

Everything is generic and data-driven (no location-specific rules): regional conventions are priors keyed by the
architectural region of tools/building_library_v2 (Natural Earth country + coordinates). Decisions are deterministic per
building id (sha256 channels). These are plausible priors, not surveyed facades.

    building_spec(building, ctx) -> dict | None      compact record for scene key facades_v1.buildings[id]

Record (read by Source/TruthTracks/TruthFacadesV1.cpp; see docs/FACADES_V1.md):
  n  opening count per edge (the native side ignores the record when the facade's openings changed since)
  w  window: [recess_m, frame kind (0 fixed, 1 casement, 2 transom, 3 sash, 4 ribbon), frame rgb (3), sill kind (0 none,
     1 stone / precast, 2 metal), sill projection m, sill height m, head kind (0 none, 1 lintel, 2 surround, 3 hood),
     head height m, trim rgb (3), trim weathering]
  g  glazing: [tint rgb (3), reflectivity, room kind upper floors, curtain share, blind share, muntin cols, muntin rows,
     muntin lightness, interior level, room depth m, building seed, lit bias, room kind ground floor]
  d  doors: [recess_m]
  s  storefronts: [recess_m, stall riser rgb (3), frame rgb (3)]
  i  attached pieces: [mesh index, x, y, z (m above the wall base), yaw deg, sx, sy, sz, 7 custom floats]
     (meshes: MESHES; custom floats per material: M_FAC_Paint rgb, roughness, metallic, pattern, weathering;
      M_FAC_Rail rgb, horizontal bar spacing, metallic, bar spacing, bar width)
"""
from __future__ import annotations

import hashlib
import math
import re

VERSION = 'facades_v1'
MESHES = ['box', 'cbox', 'cornice', 'pipe', 'rail', 'fire_escape', 'ac_split', 'ac_window', 'tank_poly', 'tank_wood', 'tank_panel',
          'solar_heater', 'chimney', 'dish', 'antenna', 'streak']
MI = {m: i for i, m in enumerate(MESHES)}
FRAME_KINDS = ['fixed', 'casement', 'transom', 'sash', 'ribbon']
MAX_ITEMS_PER_BUILDING = 3000


def unit(identity, channel):
    return int.from_bytes(hashlib.sha256(f'{VERSION}/{identity}/{channel}'.encode()).digest()[:8], 'big') / 2 ** 64


def pick(identity, channel, weights):
    items = [(k, w) for k, w in weights.items() if w > 0]
    total = sum(w for _, w in items) or 1.0
    x = unit(identity, channel) * total
    for k, w in items:
        x -= w
        if x < 0:
            return k
    return items[-1][0]


def jitter(rgb, identity, channel, amount=0.08):
    s = 1 + (unit(identity, channel) - 0.5) * 2 * amount
    return [round(min(1.0, max(0.0, c * s)), 4) for c in rgb]


# --------------------------------------------------------------------------------------------- regional groups / tables
def group(region):
    return {'north_america_suburban': 'na', 'north_america_downtown': 'na', 'australia_oceania': 'na',
            'western_europe': 'weu', 'nordic_arctic': 'nordic', 'mediterranean_europe': 'med',
            'japan': 'jp', 'east_asia': 'eas', 'south_asia': 'tropic', 'southeast_asia': 'tropic', 'himalaya_high_asia': 'tropic',
            'latin_america': 'latam', 'sub_saharan_africa': 'tropic', 'middle_east_north_africa': 'mena',
            'middle_east_gulf': 'gulf'}.get(region, 'global')


FRAMES = {'white': (.72, .72, .70), 'cream': (.58, .53, .42), 'black': (.025, .025, .027), 'anthracite': (.05, .055, .06),
          'bronze': (.07, .05, .032), 'silver': (.42, .43, .44), 'wood': (.14, .075, .035), 'green': (.035, .075, .045),
          'oxblood': (.16, .03, .025), 'grey': (.28, .29, .29)}

# group -> era -> (frame kinds, frame colours)
FRAME_STYLE = {
    'na': {'historic': ({'sash': .75, 'transom': .15, 'casement': .1}, {'white': .3, 'black': .25, 'green': .1, 'cream': .1, 'wood': .1, 'oxblood': .15}),
           'interwar': ({'sash': .6, 'casement': .2, 'transom': .2}, {'white': .35, 'black': .3, 'bronze': .15, 'cream': .2}),
           'postwar': ({'fixed': .35, 'ribbon': .25, 'sash': .2, 'casement': .2}, {'silver': .45, 'bronze': .35, 'black': .1, 'white': .1}),
           'modern': ({'fixed': .45, 'casement': .25, 'ribbon': .15, 'transom': .15}, {'black': .35, 'silver': .3, 'bronze': .2, 'white': .15})},
    'weu': {'historic': ({'transom': .45, 'casement': .35, 'sash': .2}, {'white': .55, 'wood': .15, 'green': .1, 'cream': .1, 'anthracite': .1}),
            'interwar': ({'transom': .4, 'casement': .4, 'fixed': .2}, {'white': .5, 'wood': .2, 'anthracite': .3}),
            'postwar': ({'casement': .4, 'transom': .25, 'fixed': .35}, {'white': .55, 'anthracite': .25, 'wood': .2}),
            'modern': ({'fixed': .4, 'casement': .35, 'transom': .25}, {'anthracite': .55, 'white': .3, 'wood': .15})},
    'nordic': {'*': ({'casement': .5, 'transom': .3, 'fixed': .2}, {'white': .55, 'wood': .2, 'anthracite': .25})},
    'med': {'*': ({'casement': .65, 'transom': .25, 'fixed': .1}, {'wood': .3, 'white': .3, 'green': .1, 'anthracite': .15, 'silver': .15})},
    'jp': {'*': ({'casement': .65, 'fixed': .2, 'transom': .15}, {'silver': .55, 'bronze': .3, 'black': .1, 'white': .05})},
    'eas': {'*': ({'casement': .55, 'fixed': .25, 'transom': .1, 'ribbon': .1}, {'silver': .45, 'bronze': .2, 'black': .15, 'white': .1, 'green': .1})},
    'tropic': {'*': ({'casement': .5, 'fixed': .25, 'transom': .15, 'ribbon': .1}, {'silver': .3, 'white': .25, 'black': .2, 'green': .1, 'wood': .15})},
    'latam': {'*': ({'casement': .5, 'fixed': .25, 'transom': .15, 'ribbon': .1}, {'silver': .3, 'white': .25, 'black': .25, 'wood': .2})},
    'mena': {'*': ({'fixed': .35, 'casement': .4, 'transom': .25}, {'silver': .3, 'white': .3, 'bronze': .3, 'black': .1})},
    'gulf': {'*': ({'fixed': .5, 'casement': .3, 'ribbon': .2}, {'silver': .35, 'bronze': .35, 'white': .2, 'black': .1})},
    'global': {'*': ({'casement': .4, 'fixed': .35, 'transom': .25}, {'white': .35, 'silver': .3, 'black': .2, 'wood': .15})},
}

# home curtain / blind shares per group (offices: blinds only)
COVERINGS = {'na': (.3, .3), 'weu': (.55, .15), 'nordic': (.45, .2), 'med': (.5, .15), 'jp': (.7, .1), 'eas': (.5, .2), 'tropic': (.55, .15),
             'latam': (.55, .15), 'mena': (.65, .15), 'gulf': (.6, .2), 'global': (.45, .2)}
# share of windows with an outdoor AC unit (homes, offices) and the window-unit share among them
AC = {'na': (.06, .02, .55), 'weu': (.015, .01, 0), 'nordic': (0, 0, 0), 'med': (.13, .08, .05), 'jp': (.3, .1, 0), 'eas': (.38, .18, .05),
      'tropic': (.3, .15, .2), 'latam': (.18, .1, .25), 'mena': (.3, .15, .35), 'gulf': (.25, .1, .3), 'global': (.08, .05, .1)}
# balconies on post-1945 residential: (share of buildings, continuous-slab share, solid-parapet share)
BALCONY = {'na': (.25, .2, .3), 'weu': (.45, .25, .35), 'nordic': (.5, .3, .3), 'med': (.55, .15, .3), 'jp': (.85, .85, .9), 'eas': (.6, .5, .5),
           'tropic': (.55, .2, .4), 'latam': (.5, .15, .35), 'mena': (.5, .1, .5), 'gulf': (.4, .2, .5), 'global': (.4, .2, .4)}
PIPE_RGB = {'na': {'white': .35, 'brown': .25, 'black': .2, 'zinc': .2}, 'weu': {'zinc': .55, 'white': .15, 'brown': .15, 'black': .15},
            'nordic': {'black': .4, 'zinc': .4, 'white': .2}, 'med': {'copper': .35, 'zinc': .3, 'white': .2, 'brown': .15},
            'jp': {'silver': .4, 'brown': .3, 'white': .3}, '*': {'white': .35, 'zinc': .3, 'black': .2, 'brown': .15}}
PIPE_COLOURS = {'white': (.62, .62, .6), 'brown': (.09, .055, .035), 'black': (.03, .03, .03), 'zinc': (.3, .31, .3), 'copper': (.2, .09, .045),
                'silver': (.45, .46, .46)}
STONE = (.42, .4, .35)
MASONRY = {'brick', 'stone', 'stucco', 'adobe'}
HOME_TYPES = {'midrise_residential', 'residential_tower', 'house', 'lowrise_residential'}
OFFICE_TYPES = {'office_tower', 'curtain_tower', 'midrise_commercial', 'civic'}


def start_year(tags):
    m = re.match(r'\s*~?(\d{3,4})', str((tags or {}).get('start_date', '') or (tags or {}).get('building:start_date', '')))
    return int(m[1]) if m else None


def era_of(b, g, typ, role, urban_core):
    tags = b.get('tags') or {}; f = b.get('facade_detail') or {}; bid = b['id']
    y = start_year(tags)
    if y and 1000 < y < 2100:
        return ('historic' if y < 1919 else 'interwar' if y < 1946 else 'postwar' if y < 1980 else 'modern'), f'start_date={y}'
    if f.get('old_fabric_v4') or (f.get('landmark_v1') or {}).get('kind') == 'historic' or any(k in tags for k in ('historic', 'heritage')):
        return 'historic', 'old_fabric/historic tags'
    if typ in ('curtain_tower', 'office_tower') or f.get('system') == 'curtain_wall':
        return 'modern', 'tower typology'
    masonry = role in MASONRY
    if g == 'na':
        w = {'historic': .35, 'interwar': .3, 'postwar': .2, 'modern': .15} if masonry and typ in ('lowrise_commercial', 'midrise_commercial', 'midrise_residential') \
            else {'interwar': .15, 'postwar': .45, 'modern': .4}
    elif g in ('weu', 'nordic', 'med'):
        w = {'historic': .3, 'interwar': .25, 'postwar': .3, 'modern': .15} if urban_core else {'historic': .1, 'interwar': .2, 'postwar': .45, 'modern': .25}
    elif g in ('jp', 'eas'):
        w = {'postwar': .45, 'modern': .55}
    else:
        w = {'interwar': .1, 'postwar': .5, 'modern': .4}
    return pick(bid, 'era', w), 'regional prior'


# --------------------------------------------------------------------------------------------- geometry helpers
def edge_frame(ring, i):
    a, b = ring[i], ring[(i + 1) % len(ring)]
    dx, dy = b[0] - a[0], b[1] - a[1]; L = math.hypot(dx, dy)
    return (a[0], a[1]), (dx / L, dy / L), (dy / L, -dx / L), L


def item(mesh, a, t, n, x, out, z, size, yaw_add=0.0, cd=(.5, .5, .5, .6, 0, 0, 0)):
    yaw = math.degrees(math.atan2(t[1], t[0])) + yaw_add
    px = a[0] + t[0] * x + n[0] * out; py = a[1] + t[1] * x + n[1] * out
    return [MI[mesh], round(px, 3), round(py, 3), round(z, 3), round(yaw, 2), *[round(s, 3) for s in size], *[round(float(c), 4) for c in cd]]


def roof_z_at(roof, x, y):
    """Height (m above the wall base) of the roof surface at plan point (x, y), or None outside the roof triangles."""
    V = roof.get('vertices') or []; T = roof.get('triangles') or []
    best = None
    for k in range(0, len(T) - 2, 3):
        p0, p1, p2 = V[T[k]], V[T[k + 1]], V[T[k + 2]]
        d = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(d) < 1e-9:
            continue
        l0 = ((p1[1] - p2[1]) * (x - p2[0]) + (p2[0] - p1[0]) * (y - p2[1])) / d
        l1 = ((p2[1] - p0[1]) * (x - p2[0]) + (p0[0] - p2[0]) * (y - p2[1])) / d
        l2 = 1 - l0 - l1
        if min(l0, l1, l2) >= -1e-6:
            z = l0 * p0[2] + l1 * p1[2] + l2 * p2[2]
            best = z if best is None else max(best, z)
    return best


# --------------------------------------------------------------------------------------------- style
# saturation of the scan colour after its ColorMul (scans and regional palettes are often over-saturated vs measured facades)
SATURATION = {'brick': .6, 'stucco': .72, 'adobe': .7, 'stone': .55, 'concrete': .8, 'tile_cladding': .78, 'wood_siding': .75,
              'metal_corrugated': .8, 'glass_curtain': .85}


def muted(rgb, lighter=True, chroma=.3):
    """Trim / band tone from a wall colour: keep 30 % of its chroma, 15 % lighter (or 20 % darker), luminance clamped."""
    lum = .2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2]
    c = [lum + (v - lum) * chroma for v in rgb]
    k = 1.15 if lighter else .8
    out = [min(.72, max(.05, v * k + (.03 if lighter else 0))) for v in c]
    return [round(v, 4) for v in out]


def humid(koppen):
    k = str(koppen or '')
    return k[:1] == 'A' or k[:2] in ('Cf', 'Cw', 'Df')


def wall_material(b, ctx, role, era, g):
    """Facades v2 wall record (M_WallV3): real module scale, desaturation, weathering by era / climate / material."""
    bid = b['id']; f = b['facade_detail']
    asset = (f.get('material_v2') or {}).get('asset')
    tile = (ctx.get('modules') or {}).get(asset, {})
    tile_m = float(tile['tile_m']) if tile.get('measured') else 0.0
    sat = SATURATION.get(role, .8) * (.92 + .16 * unit(bid, 'sat'))
    if str((b.get('tags') or {}).get('building:colour', '')).strip():
        sat = min(1.0, sat + .15)                       # mapped colour: keep more of it
    age = {'historic': 1.0, 'interwar': .8, 'postwar': .55, 'modern': .25}[era]
    wet = humid(ctx.get('koppen'))
    grime = min(1., age * (.55 + .35 * unit(bid, 'grime')) * (1.2 if wet else .85))
    splash = (.35 + .3 * unit(bid, 'splash')) * (1.15 if wet else .8)
    efflor = (.6 * unit(bid, 'efflor') + .2) if role == 'brick' and era in ('historic', 'interwar') else 0.0
    bio = (.25 + .5 * unit(bid, 'bio')) * age if wet and str(ctx.get('koppen', ''))[:1] in ('A', 'C') and role in ('stucco', 'stone', 'concrete', 'brick', 'adobe') else 0.0
    nk = .9 if role in ('brick', 'stone') else .6
    pl = ((f.get('plinth_v5') or {}).get('material_v2') or {}).get('asset')
    pm = (ctx.get('modules') or {}).get(pl, {})
    plinth_tile = float(pm['tile_m']) if pm.get('measured') else 0.0
    streak = min(.9, grime * (1.1 if role in ('stucco', 'stone', 'concrete', 'adobe') else .7))
    top = max(min(e['top_a_m'], e['top_b_m']) for e in f['edges']) if f.get('edges') else float(b.get('height_m') or 10)
    return [round(tile_m, 3), round(sat, 3), round(unit(bid, 'wseed'), 4), round(grime, 3), round(splash, 3), round(efflor, 3), round(bio, 3),
            nk, round(streak, 3), round(top, 2), round(plinth_tile, 3)]


def style(b, ctx):
    """Per-building window / glazing / door / storefront parameters and the facts the placement rules need."""
    f = b['facade_detail']; bid = b['id']; tags = b.get('tags') or {}
    typ = (f.get('typology_v1') or {}).get('typology') or ''
    role = (f.get('material_v2') or {}).get('role') or f.get('material') or ''
    if role == 'plaster':
        role = 'stucco'
    rv = (b.get('roof_detail') or {}).get('regional_v1') or {}
    g = group(ctx['region'])
    era, era_src = era_of(b, g, typ, role, bool(rv.get('urban_core')))
    floors = int(f.get('floors') or 1); fh = float(f.get('floor_height_m') or 3.2)
    old = bool(f.get('old_fabric_v4'))
    masonry = role in MASONRY
    table = FRAME_STYLE.get(g) or FRAME_STYLE['global']
    kinds, colours = table.get(era) or table.get('*')
    fk = pick(bid, 'frame_kind', kinds)
    fcol = jitter(FRAMES[pick(bid, 'frame_rgb', colours)], bid, 'frame_j', .06)
    # reveal depth: thick old masonry > interwar > post-war render > modern / light walls
    lo, hi = {'historic': (.22, .32), 'interwar': (.15, .22), 'postwar': (.1, .16), 'modern': (.06, .12)}[era]
    if not masonry and role not in ('concrete',):
        lo, hi = .05, .09
    recess = round(lo + (hi - lo) * unit(bid, 'recess'), 3)
    # muntins
    mcols = mrows = 1
    if era in ('historic', 'interwar') and g in ('na', 'weu', 'nordic'):
        r = unit(bid, 'muntin')
        if fk == 'sash':
            mcols, mrows = ((3, 4) if r < .35 else (2, 4) if r < .55 else (1, 1))
        elif fk in ('casement', 'transom') and r < (.35 if era == 'historic' else .15):
            mcols, mrows = 4, 3
    mlum = round(sum(fcol) / 3 / .72, 3)
    # sills / heads
    if old:
        sill = (0, 0, 0)
    elif era in ('historic', 'interwar') and masonry:
        sill = (1, .05 + .03 * unit(bid, 'sillp'), .06 + .03 * unit(bid, 'sillh'))
    elif era == 'postwar':
        sill = (1, .04, .06) if unit(bid, 'sillk') < .5 and masonry else (2, .035, .025)
    elif g in ('jp', 'eas'):
        sill = (2, .03, .02) if unit(bid, 'sillk') < .5 else (0, 0, 0)
    else:
        sill = (2, .035, .025) if unit(bid, 'sillk') < .6 else (0, 0, 0)
    head = (0, 0)
    if role in ('wood_siding', 'timber'):
        head = (2, .1) if unit(bid, 'headk') < .7 else (0, 0)
    elif era == 'historic' and masonry:
        head = {'na': lambda: pick(bid, 'headk', {1: .5, 3: .25, 0: .25}), 'weu': lambda: pick(bid, 'headk', {2: .35, 1: .35, 3: .1, 0: .2}),
                'med': lambda: pick(bid, 'headk', {2: .45, 0: .55}), 'nordic': lambda: pick(bid, 'headk', {2: .3, 1: .2, 0: .5})}.get(
            g, lambda: pick(bid, 'headk', {1: .3, 0: .7}))(), .2 + .1 * unit(bid, 'headh')
        if old and head[0] == 2:
            head = (1, head[1])     # old-fabric shutters sit beside the opening: no full surround
    elif era == 'interwar' and masonry and g in ('na', 'weu', 'nordic'):
        head = (1 if unit(bid, 'headk') < .45 else 0, .18 + .1 * unit(bid, 'headh'))
    head = (int(head[0]), round(head[1], 3))
    # trim colour: stone / precast on brick, a lighter band of the render on stucco, white boards on timber
    if role in ('wood_siding', 'timber'):
        trim = [.7, .7, .68]
    elif role == 'stucco':
        base = ((f.get('material_v2') or {}).get('plaster_v4') or {}).get('target_linear') or f.get('tint') or [.6, .58, .52]
        trim = muted(base, lighter=unit(bid, 'trim_dir') < .75)
    else:
        trim = jitter(STONE if unit(bid, 'trimk') < .7 else (.38, .37, .35), bid, 'trim_j', .1)
    trim = muted(trim, lighter=True, chroma=.6) if role not in ('stucco', 'wood_siding', 'timber') else trim
    # glazing
    gl = (f.get('typology_v1') or {}).get('glazing') or {}
    home = typ in HOME_TYPES or (typ == 'lowrise_commercial' and unit(bid, 'mixed') < .55) or f.get('use') == 'residential'
    office = typ in OFFICE_TYPES and not home
    kind_up = 0 if home else (1 if office or typ == 'lowrise_commercial' else 3 if typ in ('utility', 'warehouse') else 0)
    kind_gr = 2 if typ in ('lowrise_commercial', 'midrise_commercial') else (1 if typ in ('office_tower', 'curtain_tower', 'civic') else kind_up)
    if gl and office:
        tint = [round(c, 4) for c in gl.get('tint', (.6, .66, .68))]; refl = round(min(.6, float(gl.get('metal', .2))), 3)
    else:
        tint = jitter((.62, .68, .68) if era != 'modern' else (.55, .62, .64), bid, 'tint_j', .05)
        refl = round((.02 if home else .12) + (.1 if era == 'modern' and not home else 0) + .04 * unit(bid, 'refl'), 3)
    curt, blind = COVERINGS.get(g, COVERINGS['global'])
    if not home:
        curt, blind = .0, (.45 if era == 'modern' else .3)
    # M_FAC_Glazing per-instance layout (8 / 9 = pane size, set natively per pane); index 16 = room kind of ground-floor panes
    glaz = [*tint, refl, kind_up, round(curt, 3), round(blind, 3), mcols, 0, 0, .8 if home else .9, 4.0 if home else 6.0, mrows, mlum,
            round(unit(bid, 'seed'), 4), 1.0 if home else .8, kind_gr]
    door_recess = round(min(.35, recess + .05), 3)
    shop_frame = jitter(FRAMES[pick(bid, 'shop_rgb', {'black': .35, 'anthracite': .25, 'silver': .2, 'bronze': .1, 'wood': .1})], bid, 'shop_j', .05)
    riser = trim if unit(bid, 'riser') < .5 else shop_frame
    wm = wall_material(b, ctx, role, era, g)
    return dict(g=g, typ=typ, role=role, era=era, era_source=era_src, floors=floors, fh=fh, old=old, masonry=masonry, home=home, office=office, wm=wm,
                urban_core=bool(rv.get('urban_core')), frame_kind=fk, frame_rgb=fcol, recess=recess, sill=sill, head=head, trim=trim,
                w=[recess, FRAME_KINDS.index(fk), *fcol, sill[0], round(sill[1], 3), round(sill[2], 3), head[0], head[1], *trim,
                   round(.35 if era in ('historic', 'interwar') else .2, 3)],
                gz=glaz, d=[door_recess], s=[.12, *riser, *shop_frame])


# --------------------------------------------------------------------------------------------- placements
def _openings(e):
    return [o for o in e.get('openings') or [] if not o.get('v5_skip')]


def _is_party(e):
    ops = e.get('openings') or []
    return bool(ops) and all(o.get('v5_skip') for o in ops)


def _flat_top(e):
    return abs(e['top_a_m'] - e['top_b_m']) < .05


def place(b, st, ctx):
    """List of attached pieces (item records) for one building record."""
    f = b['facade_detail']; bid = b['id']; ring = b['roof_detail']['wall_ring']; roof = b['roof_detail']
    g = st['g']; era = st['era']; fh = st['fh']; floors = st['floors']; typ = st['typ']
    shape = roof.get('shape') or 'flat'
    pitched = shape not in ('flat',) and not roof.get('curved_v4')
    edges = f['edges']; items = []; stats = {}

    def add(kind, rec):
        items.append(rec); stats[kind] = stats.get(kind, 0) + 1

    street = set((b.get('placement_v5') or {}).get('street_edges') or []) | {f.get('entry_edge', -1)}
    paint = lambda rgb, rough=.6, metal=0., pat=0, wx=.3: (*rgb, rough, metal, pat, wx)
    trim_cd = paint(st['trim'], .75, 0, 0, .45)
    # ---- cornice and string courses (masonry, pre-1945; post-war gets a plain band)
    corn = None
    if st['masonry'] and era in ('historic', 'interwar') and (not pitched or g in ('med', 'weu')) and typ not in ('house',):
        if unit(bid, 'cornice') < (.85 if not pitched else .5):
            H = float(b.get('height_m') or floors * fh)
            h = min(1.2, .35 + .012 * H) if not pitched else .3
            corn = ('cornice', h, .55 * h + .08)
    elif era == 'postwar' and not pitched and st['masonry'] and unit(bid, 'cornice') < .25:
        corn = ('box', .3, .07)
    string_ground = st['masonry'] and era in ('historic', 'interwar') and floors >= 2 and unit(bid, 'string') < .55
    string_all = string_ground and era == 'historic' and unit(bid, 'string_all') < .35
    for i, e in enumerate(edges):
        a, t, n, L = edge_frame(ring, i)
        if L < 2 or _is_party(e) or not _openings(e):
            continue
        top = min(e['top_a_m'], e['top_b_m'])
        if corn and _flat_top(e) and top > 3:
            mesh, h, proj = corn
            add('cornice', item(mesh, a, t, n, L / 2, 0, top - h, (L + (2 * proj if mesh == 'cornice' else 0), proj, h), cd=trim_cd))
        ops = _openings(e)
        bands = []
        if string_ground:
            bands.append((fh - .12, .22, .06))
        if string_all:
            bands += [(k * fh - .06, .12, .035) for k in range(2, floors)]
        for z, h, proj in bands:
            if z + h > top - .4 or any(o['z0'] < z + h + .02 and o['z1'] > z - .02 for o in ops):
                continue
            add('string_course', item('box', a, t, n, L / 2, 0, z, (L, proj, h), cd=trim_cd))
    # ---- downpipes + gutters (pitched roofs: eave edges; old flat-roofed low-rise: a few)
    pipe_col = PIPE_COLOURS[pick(bid, 'pipe_rgb', PIPE_RGB.get(g, PIPE_RGB['*']))]
    if g not in ('tropic',) or unit(bid, 'pipes_tropic') < .4:
        for i, e in enumerate(edges):
            a, t, n, L = edge_frame(ring, i)
            if L < 4 or _is_party(e) or not _flat_top(e):
                continue
            top = e['top_a_m']
            if top < 2.4:
                continue
            eave = pitched and abs(top - float(roof.get('eaves_height_m') or top)) < .3
            if not eave and not (era in ('historic', 'interwar') and floors <= 6 and unit(bid, f'flatpipe{i}') < .3):
                continue
            ops = _openings(e)
            if eave:
                add('gutter', item('box', a, t, n, L / 2, 0, top - .14, (L, .13, .12), cd=paint(pipe_col, .45, .3, 0, .3)))
            for end in (0, 1):
                if end == 1 and L < 7:
                    continue
                for dx in (.22, .45, .7, 1.0):
                    x = dx if end == 0 else L - dx
                    if all(not (o['x0'] - .15 < x < o['x1'] + .15) for o in ops):
                        add('downpipe', item('pipe', a, t, n, x, 0, 0, (.09, .09, top - .12), cd=paint(pipe_col, .45, .3, 0, .25)))
                        break
    # ---- entrance canopies over the main door of multi-storey homes / offices
    for i, e in enumerate(edges):
        a, t, n, L = edge_frame(ring, i)
        for o in _openings(e):
            if o['kind'] != 'door' or o.get('arch_rise_m') or floors < 3 or not (st['home'] or st['office']):
                continue
            if unit(bid, f'canopy{i}.{o["x0"]}') > .55:
                continue
            w = o['x1'] - o['x0'] + 1.0; c = (o['x0'] + o['x1']) / 2
            if c - w / 2 < .1 or c + w / 2 > L - .1:
                continue
            add('door_canopy', item('box', a, t, n, c, 0, o['z1'] + .28, (w, 1.15, .16),
                                    cd=paint(st['trim'] if unit(bid, 'canopy_rgb') < .5 else (.05, .055, .06), .6, .2, 0, .3)))
    # ---- balconies (post-1945 homes; old fabric keeps its own), AC units, window grilles, fire escapes
    bal_share, bal_cont, bal_solid = BALCONY.get(g, BALCONY['global'])
    balcony = (typ in HOME_TYPES and not st['old'] and era in ('postwar', 'modern') and floors >= 2 and typ != 'house'
               and unit(bid, 'balcony') < bal_share)
    continuous = balcony and unit(bid, 'bal_cont') < bal_cont
    solid = unit(bid, 'bal_solid') < bal_solid
    rail_rgb = FRAMES[pick(bid, 'rail_rgb', {'black': .45, 'anthracite': .2, 'white': .15, 'silver': .2})]
    slab_rgb = st['trim'] if unit(bid, 'slab_rgb') < .5 else (.5, .49, .46)
    bal_depth = 1.0 + .5 * unit(bid, 'bal_depth') if not continuous else 1.2 + .5 * unit(bid, 'bal_depth')
    bal_edges = set()
    if balcony:
        cands = []
        for i, e in enumerate(edges):
            a, t, n, L = edge_frame(ring, i)
            ups = [o for o in _openings(e) if o['kind'] == 'window' and o['z0'] >= fh * .9]
            if L >= 5 and len(ups) >= 2:
                cands.append(((i in street) * 2 + (n[1] < -.3) + L / 50, i))   # street side, then equator-ish (south in the north)
        cands.sort(reverse=True)
        bal_edges = {i for _, i in cands[:1 if continuous else 2]}
    ac_home, ac_off, ac_win = AC.get(g, AC['global'])
    ac_share = ac_home if st['home'] else ac_off if st['office'] else ac_home * .5
    tags = b.get('tags') or {}
    heritage = any(k in tags for k in ('historic', 'heritage', 'listed_status', 'heritage:operator')) or st['old']
    ac_share *= {'historic': .3, 'interwar': .55, 'postwar': 1.0, 'modern': .85}[era] * (.4 if heritage else 1.0)
    if era == 'historic' and g == 'na' and not heritage:
        ac_share *= 2.5          # North-American tenement window units
    kop = str(ctx.get('koppen') or '')
    ac_share *= 1.25 if kop[:1] in ('A', 'B') or kop[:3] in ('Cfa', 'Cwa', 'Csa', 'Dfa') else .6
    old_street = era in ('historic', 'interwar') or heritage
    grille = g in ('latam', 'tropic', 'mena') and (st['home'] or typ == 'lowrise_commercial') and unit(bid, 'grille') < .6
    grille_rgb = FRAMES[pick(bid, 'grille_rgb', {'black': .5, 'white': .25, 'green': .1, 'silver': .15})]
    ac_rgb = (.72, .71, .67) if unit(bid, 'ac_rgb') < .75 else (.5, .48, .42)
    fire = None
    if g == 'na' and era in ('historic', 'interwar') and 4 <= floors <= 10 and st['masonry'] and typ in ('midrise_residential', 'lowrise_commercial', 'midrise_commercial') \
            and unit(bid, 'fire') < .45:
        best = None
        for i, e in enumerate(edges):
            a, t, n, L = edge_frame(ring, i)
            row = sorted([o for o in _openings(e) if o['kind'] == 'window' and fh * .9 <= o['z0'] < fh * 1.9], key=lambda o: o['x0'])
            if L >= 8 and len(row) >= 3:
                score = (i in street) * (1 if unit(bid, 'fire_side') < .5 else -1) + L / 100
                if best is None or score > best[0]:
                    best = (score, i, row)
        if best:
            _, i, row = best
            j = max(0, len(row) // 2 - 1)
            fire = (i, row[j]['x0'] - .35, row[j + 1]['x1'] + .35)
    for i, e in enumerate(edges):
        a, t, n, L = edge_frame(ring, i)
        ops = _openings(e)
        rows = {}
        for o in ops:
            if o['kind'] == 'window' and not o.get('storefront'):
                rows.setdefault(int((o['z0'] + .3) // fh), []).append(o)
        top = min(e['top_a_m'], e['top_b_m'])
        # continuous balconies: one slab per storey along the facade with a solid / railed front and unit partitions
        if continuous and i in bal_edges:
            xs = [o for o in ops if o['kind'] == 'window' and o['z0'] >= fh * .9]
            x0 = max(.2, min(o['x0'] for o in xs) - .5); x1 = min(L - .2, max(o['x1'] for o in xs) + .5)
            span = x1 - x0; c = (x0 + x1) / 2; d = bal_depth
            for k in range(1, floors):
                zf = k * fh
                if zf + 1.2 > top - .3:
                    break
                add('balcony', item('box', a, t, n, c, 0, zf - .18, (span, d, .18), cd=paint(slab_rgb, .8, 0, 0, .5)))
                if solid:
                    add('balcony', item('box', a, t, n, c, d - .1, zf, (span, .1, 1.1), cd=paint(slab_rgb, .8, 0, 0, .55)))
                    for side in (-1, 1):
                        add('balcony', item('box', a, t, n, c + side * (span / 2 - .05), .0, zf, (.1, d, 1.1), cd=paint(slab_rgb, .8, 0, 0, .55)))
                else:
                    add('balcony', item('rail', a, t, n, c, d - .02, zf, (span, 1, 1.05), cd=(*rail_rgb, 0, .3, .11, .014)))
                    for side in (-1, 1):
                        add('balcony', item('rail', a, t, n, c + side * span / 2, d / 2, zf, (d, 1, 1.05), yaw_add=90, cd=(*rail_rgb, 0, .3, .11, .014)))
                nparts = max(0, int(span / 6.5))
                for q in range(1, nparts + 1):
                    x = x0 + span * q / (nparts + 1)
                    add('balcony', item('box', a, t, n, x, 0, zf, (.05, d - .12, 2.2), cd=paint((.6, .6, .58), .5, 0, 0, .2)))
        for k, row in rows.items():
            row.sort(key=lambda o: o['x0'])
            for j, o in enumerate(row):
                w = o['x1'] - o['x0']; c = (o['x0'] + o['x1']) / 2; h = o['z1'] - o['z0']
                key = f'{i}.{k}.{j}'
                prev_x1 = row[j - 1]['x1'] if j else 0.0
                next_x0 = row[j + 1]['x0'] if j + 1 < len(row) else L
                in_fire = fire is not None and fire[0] == i and fire[1] - .2 < c < fire[2] + .2 and k >= 1
                on_balcony = False
                # per-window balcony (stacked: the same columns on every upper floor)
                if balcony and not continuous and i in bal_edges and k >= 1 and not in_fire:
                    col = int(round(c * 2))
                    if unit(bid, f'balcol{i}.{col}') < .7:
                        zf = k * fh; d = bal_depth
                        bw = min(w + 1.2, 2 * min(c - prev_x1, next_x0 - c) - .3, 2 * (c - .15), 2 * (L - c - .15))
                        bw = max(bw, w + .2)
                        if zf + 1.2 < top - .3 and o['z0'] - zf < 1.3:
                            on_balcony = True
                            add('balcony', item('box', a, t, n, c, 0, zf - .16, (bw, d, .16), cd=paint(slab_rgb, .8, 0, 0, .5)))
                            if solid:
                                add('balcony', item('box', a, t, n, c, d - .08, zf, (bw, .08, 1.05), cd=paint(slab_rgb, .8, 0, 0, .55)))
                            else:
                                add('balcony', item('rail', a, t, n, c, d - .02, zf, (bw, 1, 1.05), cd=(*rail_rgb, 0, .3, .11, .014)))
                                for side in (-1, 1):
                                    add('balcony', item('rail', a, t, n, c + side * bw / 2, d / 2, zf, (d, 1, 1.05), yaw_add=90,
                                                        cd=(*rail_rgb, 0, .3, .11, .014)))
                if continuous and i in bal_edges and k >= 1:
                    on_balcony = True
                # AC units
                side = (.3 if i in street else 1.4) if old_street else (.8 if i in street else 1.2)   # old fronts: units go to the back
                if not in_fire and unit(bid, f'ac{key}') < ac_share * side:
                    if on_balcony:
                        x = c + (w / 2 + .1) * (1 if unit(bid, f'acs{key}') < .5 else -1)
                        add('ac', item('ac_split', a, t, n, x, .25, k * fh + .35, (1, 1, 1), cd=paint(ac_rgb, .5, 0, 0, .35)))
                    elif ac_win > 0 and unit(bid, f'acw{key}') < ac_win and w <= 1.6 and o['z0'] > 1.5:
                        add('ac', item('ac_window', a, t, n, c, -st['recess'] + .22, o['z0'] + .02, (1, 1, 1), cd=paint(ac_rgb, .5, 0, 0, .4)))
                    elif next_x0 - o['x1'] >= 1.25 and o['z0'] > 2.0:
                        add('ac', item('ac_split', a, t, n, o['x1'] + .62, 0, o['z0'] + .15, (1, 1, 1), cd=paint(ac_rgb, .5, 0, 0, .35)))
                        if unit(bid, f'acr{key}') < .6:
                            add('rust_streak', item('streak', a, t, n, o['x1'] + .62, 0, o['z0'] - .2, (.6, 1, .6 + .8 * unit(bid, f'acl{key}')),
                                                    cd=(.45 + .3 * unit(bid, f'acd{key}'), .8, 4, 0, 0, 0, 0)))
                    elif o['z0'] > 2.6 and k >= 1 and all(not (b2['x0'] < c + .45 and b2['x1'] > c - .45 and b2['z1'] > o['z0'] - 1.05 and b2['z0'] < o['z0'])
                                                          for b2 in ops if b2 is not o):
                        add('ac', item('ac_split', a, t, n, c, 0, o['z0'] - .66, (1, 1, 1), cd=paint(ac_rgb, .5, 0, 0, .35)))
                        if unit(bid, f'acr{key}') < .6:
                            add('rust_streak', item('streak', a, t, n, c, 0, o['z0'] - 1.0, (.6, 1, .6 + .8 * unit(bid, f'acl{key}')),
                                                    cd=(.45 + .3 * unit(bid, f'acd{key}'), .8, 4, 0, 0, 0, 0)))
                # security grilles on the lower floors
                if grille and k <= 1 and not on_balcony and unit(bid, f'gr{key}') < (.75 if k == 0 else .4):
                    add('grille', item('rail', a, t, n, c, .03, o['z0'] - .03, (w + .08, 1, h + .06), cd=(*grille_rgb, .45, .3, .12, .014)))
        if fire is not None and fire[0] == i:
            fx0, fx1 = fire[1], fire[2]
            for k in range(1, floors):
                zf = k * fh
                if zf + 1.0 > top - .2:
                    break
                add('fire_escape', item('fire_escape', a, t, n, (fx0 + fx1) / 2, 0, zf - .05, (fx1 - fx0, 1.25, fh), cd=(.03, .03, .03, 0, .3, .1, .012)))
    # ---- rooftop equipment
    items += roof_items(b, st, ctx, stats)
    return items[:MAX_ITEMS_PER_BUILDING], stats


def roof_items(b, st, ctx, stats):
    from shapely.geometry import Point, Polygon
    from shapely import affinity
    f = b['facade_detail']; bid = b['id']; roof = b['roof_detail']; g = st['g']; era = st['era']; floors = st['floors']
    shape = roof.get('shape') or 'flat'; out = []
    ring = roof.get('wall_ring') or b['footprint']
    try:
        poly = Polygon([p[:2] for p in ring]).buffer(0)
    except Exception:
        return out
    if poly.is_empty or poly.area < 25 or roof.get('curved_v4') or f.get('use') in ('canopy', 'parking', 'garage') or b.get('open_structure_v1'):
        return out

    def add(kind, rec):
        out.append(rec); stats[kind] = stats.get(kind, 0) + 1

    paint = lambda rgb, rough=.6, metal=0., pat=0, wx=.3: (*rgb, rough, metal, pat, wx)
    if shape == 'flat':
        z = float(roof.get('eaves_height_m') or max(p[2] for p in roof.get('vertices') or [[0, 0, b.get('height_m', 3)]]))
        occupied = []
        for m in ((f.get('typology_v1') or {}).get('modules') or []):
            if m.get('role') in ('penthouse', 'crown'):
                cx, cy = m['position_m'][:2]; sx, sy = m['scale'][:2]
                occupied.append(affinity.translate(affinity.rotate(Polygon([(-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)]),
                                                                   m['yaw_degrees'], origin=(0, 0)), cx, cy).buffer(1.0))
        for m in ((b.get('roof_furnishings') or {}).get('modules') or []):
            if m['kind'] in ('RoofHVAC', 'RoofVent'):
                cx, cy = m['position_m'][:2]; sx, sy = m['scale'][:2]
                occupied.append(Point(cx, cy).buffer(max(sx, sy) / 2 + .8))
        safe = poly.buffer(-1.4)
        if safe.is_empty:
            return out
        rect = list(poly.minimum_rotated_rectangle.exterior.coords)
        e0 = max(zip(rect, rect[1:]), key=lambda pq: math.dist(*pq))
        yaw = math.degrees(math.atan2(e0[1][1] - e0[0][1], e0[1][0] - e0[0][0]))

        def spot(w, d, channel, centre_bias=False):
            c = safe.centroid if centre_bias else None
            minx, miny, maxx, maxy = safe.bounds
            for k in range(40):
                if c is not None and k < 12:
                    x = c.x + (unit(bid, f'{channel}x{k}') - .5) * min(6, maxx - minx) * k / 12
                    y = c.y + (unit(bid, f'{channel}y{k}') - .5) * min(6, maxy - miny) * k / 12
                else:
                    x = minx + (maxx - minx) * unit(bid, f'{channel}x{k}'); y = miny + (maxy - miny) * unit(bid, f'{channel}y{k}')
                fp = affinity.translate(affinity.rotate(Polygon([(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)]), yaw, origin=(0, 0)), x, y)
                if safe.contains(fp) and not any(fp.intersects(o) for o in occupied):
                    occupied.append(fp.buffer(.7))
                    return x, y
            return None
        has_penthouse = any(m.get('role') == 'penthouse' for m in ((f.get('typology_v1') or {}).get('modules') or []))
        min_floors = 4 if g in ('jp', 'eas') else 5
        if not has_penthouse and floors >= min_floors and unit(bid, 'lift') < (.85 if floors >= 7 else .5) and poly.area > 150:
            w, d, h = 2.6 + 1.2 * unit(bid, 'lw'), 3.0 + 1.6 * unit(bid, 'ld'), 2.7 + .6 * unit(bid, 'lh')
            p = spot(w, d, 'lift', True)
            if p:
                col = st['trim'] if st['masonry'] and unit(bid, 'lift_rgb') < .4 else jitter((.46, .45, .42), bid, 'lift_j', .12)
                add('lift_housing', [MI['cbox'], round(p[0], 3), round(p[1], 3), round(z, 3), round(yaw, 2), round(w, 3), round(d, 3), round(h, 3),
                                     *paint(col, .85, 0, 0, .55)])
        # water tanks / solar water heaters by region
        tank = None
        if g in ('latam', 'tropic', 'mena') and floors <= 8:
            tank = ('tank_poly', .75)
        elif g == 'gulf':
            tank = ('tank_poly', .45)
        elif g == 'jp' and era == 'postwar' and floors >= 4:
            tank = ('tank_panel', .4)
        elif g == 'eas' and floors >= 4:
            tank = ('tank_panel', .3)
        elif g == 'na' and era in ('historic', 'interwar') and floors >= 6 and st['urban_core']:
            tank = ('tank_wood', .2)
        elif g == 'med' and floors <= 6:
            tank = ('tank_poly', .08)
        if tank and unit(bid, 'tank') < tank[1]:
            mesh = tank[0]
            count = 1 if mesh in ('tank_wood', 'tank_panel') else 1 + int(unit(bid, 'tank_n') * min(3, poly.area / 120))
            for q in range(count):
                if mesh == 'tank_poly':
                    dia = 1.0 + .6 * unit(bid, f'tank_d{q}'); s = (dia, dia, 1.1 + .7 * unit(bid, f'tank_h{q}'))
                    col = {'black': (.025, .025, .027), 'blue': (.04, .12, .3), 'white': (.62, .62, .6), 'beige': (.45, .38, .26)}[
                        pick(bid, 'tank_rgb', {'black': .5, 'blue': .2, 'white': .2, 'beige': .1} if g != 'mena' else {'white': .4, 'black': .3, 'blue': .2, 'beige': .1})]
                    cd = paint(col, .45, 0, 0, .3)
                elif mesh == 'tank_wood':
                    dia = 4.0 + 1.5 * unit(bid, 'tank_d'); s = (dia, dia, dia * 1.45); cd = paint((.22, .14, .08), .85, 0, 5, .6)
                else:
                    sz = 2.0 + 1.5 * unit(bid, 'tank_d'); s = (sz * 1.3, sz, sz * .95); cd = paint((.55, .56, .5) if unit(bid, 'tank_rgb') < .6 else (.45, .5, .55), .5, 0, 4, .4)
                p = spot(s[0] + .4, s[1] + .4, f'tank{q}')
                if p:
                    add('water_tank', [MI[mesh], round(p[0], 3), round(p[1], 3), round(z, 3), round(yaw, 2), *[round(v, 3) for v in s], *cd])
        solar = {'mena': .35, 'eas': .25, 'tropic': .12, 'latam': .1, 'med': .08, 'gulf': .2}.get(g, 0)
        if floors <= 8 and unit(bid, 'solar') < solar:
            for q in range(1 + int(unit(bid, 'solar_n') * 2)):
                p = spot(2.4, 2.4, f'solar{q}')
                if p:
                    add('solar_heater', [MI['solar_heater'], round(p[0], 3), round(p[1], 3), round(z, 3), round(0.0 if ctx['lat'] >= 0 else 180.0, 2), 1, 1, 1,
                                         *paint((.6, .6, .58), .4, .5, 0, .4)])
        dish = {'mena': .6, 'gulf': .4, 'med': .25, 'latam': .2, 'tropic': .3}.get(g, .06)
        if st['home'] and unit(bid, 'dish') < dish:
            for q in range(1 + int(unit(bid, 'dish_n') * (3 if g in ('mena', 'gulf') else 1.5))):
                p = spot(1.0, 1.0, f'dish{q}')
                if p:
                    add('dish', [MI['dish'], round(p[0], 3), round(p[1], 3), round(z, 3), round(-30 + 60 * unit(bid, f'dish_y{q}') if ctx['lat'] >= 0 else 150 + 60 * unit(bid, f'dish_y{q}'), 2),
                                 1, 1, 1, *paint((.62, .62, .6) if unit(bid, f'dish_c{q}') < .8 else (.2, .2, .2), .4, .1, 0, .3)])
        return out
    # pitched / hipped: chimneys (Europe / North America / Mediterranean), TV antennas
    V = roof.get('vertices') or []
    if not V:
        return out
    zmax = max(p[2] for p in V)
    ridge = [p for p in V if p[2] >= zmax - .05]
    chim = {'weu': .85, 'nordic': .7, 'na': .5, 'med': .6, 'latam': .1, 'global': .2}.get(g, 0)
    if era == 'modern':
        chim *= .25
    elif era == 'postwar':
        chim *= .6
    if unit(bid, 'chimney') < chim and len(ridge) >= 1:
        if len(ridge) >= 2:
            p0, p1 = max(((p, q) for p in ridge for q in ridge), key=lambda pq: math.dist(pq[0][:2], pq[1][:2]))
        else:
            p0 = p1 = ridge[0]
        nchim = 1 + (unit(bid, 'chim_n') < .35 and math.dist(p0[:2], p1[:2]) > 8)
        for q in range(nchim):
            fpos = pick(bid, f'chim_f{q}', {.12: .35, .5: .3, .88: .35}) if nchim == 1 else (.15, .85)[q]
            x = p0[0] + (p1[0] - p0[0]) * fpos; y = p0[1] + (p1[1] - p0[1]) * fpos
            off = (unit(bid, f'chim_o{q}') - .5) * 1.6
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]; dl = math.hypot(dx, dy) or 1
            x += -dy / dl * off; y += dx / dl * off
            if not poly.buffer(-.6).contains(Point(x, y)):
                continue
            zr = roof_z_at(roof, x, y)
            if zr is None:
                continue
            w, d = .55 + .3 * unit(bid, f'chim_w{q}'), .5 + .5 * unit(bid, f'chim_d{q}')
            hgt = (zmax - zr) + .7 + .6 * unit(bid, f'chim_h{q}')
            brick = st['role'] == 'brick' or unit(bid, 'chim_brick') < .5
            col = (.3, .12, .07) if brick else st['trim']
            yaw = math.degrees(math.atan2(dy, dx))
            add('chimney', [MI['chimney'], round(x, 3), round(y, 3), round(zr - .5, 3), round(yaw, 2), round(w, 3), round(d, 3), round(hgt + .5, 3),
                            *paint(jitter(col, bid, f'chim_c{q}', .12), .85, 0, 3 if brick else 0, .6)])
    ant = {'weu': .25, 'med': .45, 'jp': .35, 'eas': .2, 'latam': .2, 'na': .1}.get(g, .1)
    if st['home'] and len(ridge) >= 1 and unit(bid, 'antenna') < ant:
        p = ridge[int(unit(bid, 'ant_p') * len(ridge)) % len(ridge)]
        cx, cy = poly.centroid.x, poly.centroid.y
        x, y = p[0] + (cx - p[0]) * .25, p[1] + (cy - p[1]) * .25
        zr = roof_z_at(roof, x, y)
        if zr is not None:
            add('antenna', [MI['antenna'], round(x, 3), round(y, 3), round(zr - .05, 3), round(360 * unit(bid, 'ant_yaw'), 2), 1, 1, 1, *paint((.4, .4, .4), .5, .6, 0, .3)])
    return out


def building_spec(b, ctx):
    f = b.get('facade_detail') or {}
    ring = (b.get('roof_detail') or {}).get('wall_ring')
    if not f.get('edges') or not ring or len(ring) != len(f['edges']) or f.get('use') == 'canopy' or b.get('open_structure_v1') \
            or b.get('floating_v1'):
        return None, {}
    st = style(b, ctx)
    items, stats = place(b, st, ctx)
    rec = dict(n=[len(e.get('openings') or []) for e in f['edges']], w=st['w'], g=st['gz'], d=st['d'], s=st['s'], m=st['wm'], i=items,
               era=st['era'])
    return rec, dict(stats, era=st['era'], frame=st['frame_kind'], group=st['g'])
