"""MIT. Regional building material library v1 resolver (pure functions, no I/O except load_library).

    region_for(lat, lon, country_code=None, urban_core=None) -> region key
    use_for(tags, height_m=None, area_m2=None)                -> house|apartments|commercial|highrise|industrial|outbuilding
    wall_role_from_tags(tags) / roof_role_from_tags(tags, roof_shape)
    resolve(library, region, use, kind, role)                 -> (ordered asset ids, provenance string)
    select(library, building, region, ...)                    -> material_v2 records for facade_detail / roof_detail

The data (palette, priors, tints, window styles) lives in data/assets/buildings_v2/library_v1.json, written
by tools/build_building_library_v2.py.  This module never touches the hash-locked v1 building tools or
catalogs; v1 roles stay authoritative wherever the v1 wall/roof preparation is active.

REGION LIMITS (documented heuristics, not a survey of building stock):
  * Country code wins over coordinates.  Coordinates use coarse lat/lon boxes, so border areas
    (US/MX, FR south, south China / Indochina, Sahel, Caucasus) can land in the neighbouring region.
  * 'north_america_downtown' is never returned from coordinates alone; pass urban_core=True (dense CBD
    evidence) or let select() promote tall / commercial buildings via regional_context().
  * AU/NZ map to north_america_suburban (car-oriented detached suburbs); Eastern Europe and Russia
    south of 60N map to western_europe (palette includes prefab panel concrete for apartments);
    Central Asia + Caucasus map to middle_east_north_africa; Southeast Asia and the Pacific map to
    south_asia (tropical concrete-frame / render / corrugated-metal stock); SG/HK/MO/TW to east_asia.
  * Anything unmatched returns 'global' (the default palette defines every role).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / 'data/assets/buildings_v2/library_v1.json'
VERSION = 'building_material_v2'

REGIONS = ('north_america_suburban', 'north_america_downtown', 'latin_america', 'western_europe', 'mediterranean_europe',
           'east_asia', 'south_asia', 'sub_saharan_africa', 'middle_east_north_africa', 'nordic_arctic',
           # finer regions (regional buildings v1; parents in library fallback.region): japan -> east_asia,
           # southeast_asia / himalaya_high_asia -> south_asia, australia_oceania -> north_america_suburban,
           # middle_east_gulf -> middle_east_north_africa
           'japan', 'southeast_asia', 'himalaya_high_asia', 'australia_oceania', 'middle_east_gulf')
USES = ('house', 'apartments', 'commercial', 'highrise', 'industrial', 'outbuilding')
WALL_ROLES = ('brick', 'stucco', 'wood_siding', 'concrete', 'stone', 'metal_corrugated', 'glass_curtain', 'adobe', 'tile_cladding')
ROOF_ROLES = ('asphalt_shingle', 'wood_shingle', 'clay_tile', 'concrete_tile', 'slate', 'metal_corrugated', 'membrane_flat', 'green_roof', 'thatch')

_C = {}
for _region, _codes in {
    'north_america_suburban': 'US CA AU NZ BM PM',
    'latin_america': 'MX GT BZ SV HN NI CR PA CU JM HT DO PR BS TT BB LC VC GD AG DM KN AW CW BQ SX KY TC VG VI AI MS GP MQ BL MF '
                     'CO VE GY SR GF EC PE BO BR PY UY AR CL FK',
    'western_europe': 'GB UK IE FR BE NL LU DE AT CH LI DK PL CZ SK HU SI EE LV LT BY UA MD RO RU IM JE GG',
    'mediterranean_europe': 'ES PT IT GR MT CY HR BA ME AL MK RS XK BG TR SM VA AD MC GI',
    'nordic_arctic': 'NO SE FI IS GL FO SJ AX AQ',
    'middle_east_north_africa': 'MA DZ TN LY EG EH MR SD IL PS LB SY JO IQ IR SA YE OM AE QA BH KW AF KZ UZ TM KG TJ AZ AM GE',
    'sub_saharan_africa': 'SN GM GW GN SL LR CI GH TG BJ NG NE ML BF TD CM CF GQ GA CG CD AO ZM ZW MW MZ TZ KE UG RW BI SS ET ER DJ SO '
                          'NA BW ZA LS SZ MG MU SC KM CV ST RE YT SH',
    'south_asia': 'IN PK BD LK NP BT MV MM TH LA KH VN MY ID PH BN TL PG FJ SB VU WS TO KI TV NR FM MH PW NC PF CK NU WF',
    'east_asia': 'CN JP KR KP TW HK MO MN SG',
}.items():
    for _code in _codes.split():
        _C[_code] = _region


def region_for(lat, lon, country_code=None, urban_core=None):
    """Pure region heuristic.  country_code: ISO 3166-1 alpha-2 (case-insensitive); 'UK' accepted."""
    if not (isinstance(lat, (int, float)) and isinstance(lon, (int, float)) and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError('invalid lat/lon')
    cc = (country_code or '').strip().upper()[:2] or None
    region = _C.get(cc) if cc else None
    if region:
        # Large countries spanning two regions.
        if cc in ('US', 'CA', 'RU') and lat >= 60:
            region = 'nordic_arctic'
        elif cc == 'FR' and lat < 44.5 and lon > -1.5:
            region = 'mediterranean_europe'
        elif cc in ('TD', 'NE', 'ML') and lat > 17.5:
            region = 'middle_east_north_africa'
    else:
        region = _region_from_coords(lat, lon)
    if urban_core and region == 'north_america_suburban':
        region = 'north_america_downtown'
    return region


FINE = {'JP': 'japan', 'AU': 'australia_oceania', 'NZ': 'australia_oceania',
        'OM': 'middle_east_gulf', 'AE': 'middle_east_gulf', 'QA': 'middle_east_gulf', 'BH': 'middle_east_gulf', 'KW': 'middle_east_gulf',
        'SA': 'middle_east_gulf', 'YE': 'middle_east_gulf'}
for _code in 'VN LA KH TH MM MY ID PH BN TL'.split():
    FINE[_code] = 'southeast_asia'
HIMALAYA = {'NP': 1800., 'BT': 1800., 'IN': 2200., 'PK': 2200., 'CN': 2200., 'AF': 2200., 'TJ': 2200., 'KG': 2200.}


def fine_region(lat, lon, country_code=None, elevation_m=None):
    """Finer architectural region (regional buildings v1): country polygon first, then elevation, then coarse coordinates.

    Himalaya / High Asia = Nepal and Bhutan above ~1800 m and the high plateaus/valleys (>= 2200 m) of the surrounding
    countries between 26-40 N / 68-105 E; lowland Nepal stays south_asia."""
    cc = (country_code or '').strip().upper()[:2] or None
    region = region_for(lat, lon, cc)
    if cc is None:  # no country polygon: coarse boxes for the finer regions
        if 24 <= lat <= 46 and 122.5 <= lon <= 146.5 and not (lat < 38.7 and lon < 129.6):
            cc = 'JP'
        elif -48 <= lat <= -10 and 112 <= lon <= 179:
            cc = 'AU'
        elif region == 'south_asia' and -11 <= lat <= 28.5 and 92.2 <= lon <= 141:
            cc = 'VN'  # any South-East Asian code
        elif 12 <= lat <= 30 and 46 <= lon <= 60 and region == 'middle_east_north_africa':
            cc = 'OM'
    if cc in FINE and not (cc == 'AU' and lat > -10):
        region = FINE[cc]
    elev = float(elevation_m) if isinstance(elevation_m, (int, float)) else None
    if elev is not None and 26 <= lat <= 40 and 68 <= lon <= 105:
        threshold = HIMALAYA.get(cc, 2200.) if cc else 2200.
        if elev >= threshold and (cc in HIMALAYA or cc is None):
            region = 'himalaya_high_asia'
    return region


def region_for_scene(scene):
    """(region, country_code, source) for a scene origin; Natural Earth admin-0 lookup when tools/country_lookup_v1 exists."""
    o = scene['origin']; lat, lon = float(o['latitude']), float(o['longitude'])
    cc, source = None, 'coarse_coordinates'
    try:
        import country_lookup_v1
        cc = country_lookup_v1.country_code(lat, lon); source = 'natural_earth_admin0' if cc else 'coarse_coordinates'
    except Exception:  # module/data missing: coarse boxes
        cc = None
    return fine_region(lat, lon, cc, o.get('altitude_m')), cc, source


def _region_from_coords(lat, lon):
    if lat >= 66 or lat <= -60:
        return 'nordic_arctic'
    # Fennoscandia / Iceland / Greenland
    if (lat >= 57.5 and 4 <= lon <= 32) or (lat >= 63 and -25 <= lon <= -12) or (lat >= 59 and -75 <= lon <= -10):
        return 'nordic_arctic'
    # North America vs Mexico / Caribbean / Central + South America
    if -162 <= lon <= -154 and 18 <= lat <= 23:
        return 'north_america_suburban'  # Hawaii
    if -170 <= lon <= -50:
        if lat >= 60:
            return 'nordic_arctic'
        border = 31.5 if lon < -108 else 29.5 if lon < -100 else 26.0 if lon < -97 else 24.5
        if lat >= border and lon <= -52:
            return 'north_america_suburban'
        return 'latin_america'
    if -120 <= lon <= -30 and lat < 15:
        return 'latin_america'
    # Europe / Mediterranean / Turkey / Caucasus
    if 34 <= lat <= 72 and -25 <= lon <= 45:
        if (lon >= 40 and lat < 44) or (35 <= lon < 40 and lat < 36.9):  # Caucasus, Levant
            return 'middle_east_north_africa'
        if (lon < -1.5 and lat < 35.95) or (-1.5 <= lon < 11.6 and lat < 37.4):  # Maghreb coast
            return 'middle_east_north_africa'
        if (lat < 43.8 and lon < 3.5) or (lat < 44.5 and 3.5 <= lon < 19) or (lat < 42.6 and 19 <= lon <= 45):
            return 'mediterranean_europe'
        return 'western_europe'
    # Arabian peninsula (before the Africa box, which overlaps it)
    if 12 <= lat <= 33 and 42 <= lon <= 60:
        return 'middle_east_north_africa'
    # Africa
    if -36 <= lat <= 38 and -18 <= lon <= 52:
        if lat > 17.5 or (lat >= 10 and 22 <= lon < 36):  # Sahara + Sudan
            return 'middle_east_north_africa'
        return 'sub_saharan_africa'
    if -27 <= lat <= -11 and 42 <= lon <= 64:  # Madagascar / Mascarenes
        return 'sub_saharan_africa'
    # Arabia / Iran / Afghanistan / Central Asia
    if 12 <= lat <= 42 and 34 <= lon <= 75:
        if lon >= 66 and lat < 36.5 and not (lon < 70 and lat > 29.5):
            return 'south_asia'
        return 'middle_east_north_africa'
    if 36 <= lat <= 56 and 45 <= lon <= 88:
        return 'middle_east_north_africa' if lat < 51 else 'western_europe'
    # Russia (Siberia / far east) south of 66N
    if 50 <= lat < 66 and 45 <= lon <= 180:
        return 'nordic_arctic' if lat >= 60 else 'western_europe'
    # South Asia
    if 5 <= lat <= 36.5 and 66 <= lon < 92:
        return 'south_asia'
    # East Asia incl. south China, Japan, Korea, Mongolia, Taiwan
    if 18 <= lat <= 54 and 92 <= lon <= 150 and (lat >= 22 or lon >= 106.5 and lat >= 20.5 and lon <= 122):
        return 'east_asia'
    if 1.1 <= lat <= 1.5 and 103.6 <= lon <= 104.1:
        return 'east_asia'  # Singapore
    # Southeast Asia + Pacific islands
    if -12 <= lat <= 28 and 92 <= lon <= 180:
        return 'south_asia'
    # Australia / New Zealand
    if -48 <= lat <= -9 and 112 <= lon <= 180:
        return 'north_america_suburban' if (lon < 155 and lat < -10) or lat < -33 else 'south_asia'
    if lat < 0 and -180 <= lon < -120:
        return 'south_asia'  # Polynesia
    return 'global'


# ------------------------------------------------------------------------------------------------- uses
_USE_TAGS = {
    'house': {'house', 'detached', 'semidetached_house', 'semi', 'terrace', 'bungalow', 'villa', 'cabin', 'farm', 'static_caravan', 'houseboat', 'hut'},
    'apartments': {'apartments', 'residential', 'dormitory', 'flats'},
    'commercial': {'commercial', 'retail', 'office', 'hotel', 'civic', 'public', 'school', 'university', 'college', 'hospital', 'kindergarten',
                   'church', 'mosque', 'temple', 'chapel', 'cathedral', 'synagogue', 'shrine', 'government', 'train_station', 'transportation',
                   'supermarket', 'kiosk', 'fire_station', 'townhall', 'museum', 'library', 'sports_hall', 'stadium'},
    'industrial': {'industrial', 'warehouse', 'manufacture', 'factory', 'hangar', 'storage_tank', 'service', 'depot'},
    'outbuilding': {'garage', 'garages', 'shed', 'outbuilding', 'barn', 'stable', 'cowshed', 'farm_auxiliary', 'greenhouse', 'carport', 'roof', 'sty', 'allotment_house', 'boathouse'},
}


def _number(v):
    m = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*', str(v)) if v is not None else None
    return float(m[1]) if m else None


def use_for(tags, height_m=None, area_m2=None):
    tags = tags or {}
    levels = _number(tags.get('building:levels'))
    height = height_m if isinstance(height_m, (int, float)) else _number(tags.get('height'))
    tall = (height is not None and height >= 30) or (levels is not None and levels >= 10)
    for key in ('building:use', 'building', 'building:part'):
        raw = str(tags.get(key, '')).strip().lower()
        for use, kinds in _USE_TAGS.items():
            if raw in kinds:
                if use in ('apartments', 'commercial') and tall:
                    return 'highrise'
                return use
    if tall:
        return 'highrise'
    if area_m2 is not None and area_m2 < 40:
        return 'outbuilding'
    if (height is not None and height > 12) or (levels is not None and levels >= 4):
        return 'apartments'
    if area_m2 is not None and area_m2 > 2500:
        return 'industrial'
    return 'house'


def regional_context(region, use, height_m=None, tags=None):
    """Promote North-American CBD stock: towers and mid-rise commercial use the downtown palette."""
    if region == 'north_america_suburban':
        levels = _number((tags or {}).get('building:levels'))
        if use == 'highrise' or (use == 'commercial' and ((height_m or 0) >= 15 or (levels or 0) >= 4)):
            return 'north_america_downtown'
    return region


# ------------------------------------------------------------------------------------------------- tags -> roles
WALL_MATERIAL = {
    'brick': ('brick', None), 'bricks': ('brick', None), 'clinker': ('brick', None),
    'plaster': ('stucco', None), 'stucco': ('stucco', None), 'render': ('stucco', None), 'rendered': ('stucco', None), 'lime': ('stucco', None),
    'concrete': ('concrete', None), 'reinforced_concrete': ('concrete', None), 'precast_concrete': ('concrete', 'precast'),
    'cement_block': ('concrete', 'cmu'), 'concrete_block': ('concrete', 'cmu'), 'cinder_block': ('concrete', 'cmu'), 'block': ('concrete', 'cmu'),
    'wood': ('wood_siding', None), 'timber': ('wood_siding', None), 'timber_framing': ('wood_siding', None), 'log': ('wood_siding', None),
    'vinyl': ('wood_siding', 'painted'), 'siding': ('wood_siding', None), 'bamboo': ('wood_siding', 'bamboo'),
    'stone': ('stone', None), 'sandstone': ('stone', 'sandstone'), 'limestone': ('stone', 'limestone'), 'granite': ('stone', 'granite'),
    'marble': ('stone', 'limestone'), 'coral': ('stone', 'coral'),
    'metal': ('metal_corrugated', None), 'steel': ('metal_corrugated', None), 'metal_plates': ('metal_corrugated', None), 'tin': ('metal_corrugated', None),
    'corrugated_metal': ('metal_corrugated', None), 'aluminium': ('metal_corrugated', 'painted'), 'aluminum': ('metal_corrugated', 'painted'),
    'glass': ('glass_curtain', None), 'mirror': ('glass_curtain', None),
    'adobe': ('adobe', None), 'mud': ('adobe', None), 'clay': ('adobe', None), 'earth': ('adobe', None), 'rammed_earth': ('adobe', None),
    'loam': ('adobe', None), 'cob': ('adobe', None),
    'tiles': ('tile_cladding', None), 'tile': ('tile_cladding', None), 'ceramic': ('tile_cladding', None), 'ceramic_tiles': ('tile_cladding', None),
}
ROOF_MATERIAL = {
    'roof_tiles': ('clay_tile', None), 'tiles': ('clay_tile', None), 'tile': ('clay_tile', None), 'clay': ('clay_tile', None),
    'clay_tiles': ('clay_tile', None), 'ceramic': ('clay_tile', None), 'terracotta': ('clay_tile', None),
    'concrete_tiles': ('concrete_tile', None), 'concrete': ('concrete_tile', 'flat_is_membrane'),
    'slate': ('slate', None), 'stone': ('slate', None),
    'metal': ('metal_corrugated', None), 'metal_sheet': ('metal_corrugated', None), 'tin': ('metal_corrugated', None), 'steel': ('metal_corrugated', None),
    'copper': ('metal_corrugated', 'standing_seam'), 'zinc': ('metal_corrugated', 'standing_seam'), 'aluminium': ('metal_corrugated', None),
    'eternit': ('metal_corrugated', 'fibre_cement'), 'fibre_cement': ('metal_corrugated', 'fibre_cement'), 'asbestos': ('metal_corrugated', 'fibre_cement'),
    'asphalt': ('asphalt_shingle', 'flat_is_membrane'), 'asphalt_shingle': ('asphalt_shingle', None), 'shingle': ('asphalt_shingle', None),
    'shingles': ('asphalt_shingle', None), 'roofing_felt': ('membrane_flat', None), 'tar_paper': ('membrane_flat', None), 'bitumen': ('membrane_flat', None),
    'pvc': ('membrane_flat', 'white'), 'tpo': ('membrane_flat', 'white'), 'epdm': ('membrane_flat', None), 'gravel': ('membrane_flat', 'gravel'),
    'pebblestone': ('membrane_flat', 'gravel'), 'wood': ('wood_shingle', None), 'wooden_shingle': ('wood_shingle', None),
    'grass': ('green_roof', None), 'plants': ('green_roof', None), 'green': ('green_roof', None), 'sedum': ('green_roof', None),
    'thatch': ('thatch', None), 'straw': ('thatch', None), 'reed': ('thatch', None), 'palm_leaves': ('thatch', None),
    'solar_panels': ('membrane_flat', 'solar'),
}
FLAT_SHAPES = {'flat', 'skillion'}
PITCHED_ONLY = {'thatch', 'clay_tile', 'slate', 'asphalt_shingle', 'wood_shingle', 'concrete_tile'}
COLOURS = {'white': '#eeeeea', 'grey': '#808080', 'gray': '#808080', 'lightgrey': '#c4c4c0', 'darkgrey': '#4a4a48', 'silver': '#b8bab6',
           'red': '#993f32', 'darkred': '#6e2a22', 'maroon': '#5e2620', 'brown': '#73533a', 'beige': '#d6c8a9', 'tan': '#c2a77f',
           'cream': '#e8dfc4', 'ivory': '#ece6d0', 'yellow': '#d5c074', 'gold': '#c9a548', 'orange': '#c47e45', 'pink': '#d9a3a0',
           'salmon': '#d58e78', 'blue': '#55758a', 'lightblue': '#9fb7c6', 'navy': '#2c3a4e', 'green': '#6c7960', 'darkgreen': '#3f4d39',
           'olive': '#6f6c45', 'teal': '#3f6f6c', 'black': '#252729', 'terracotta': '#b5654a', 'sand': '#d2bf96', 'ochre': '#c6913f'}


def srgb_to_linear(value):
    value = str(value).strip().lower()
    value = COLOURS.get(value, value)
    if re.fullmatch(r'#[0-9a-f]{3}', value):
        value = '#' + ''.join(c * 2 for c in value[1:])
    if not re.fullmatch(r'#[0-9a-f]{6}', value):
        return None
    lin = lambda v: v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4  # noqa: E731
    return [round(lin(int(value[i:i + 2], 16) / 255), 6) for i in (1, 3, 5)]


def _first_token(raw):
    return re.split(r'[;,]', str(raw or '').strip().lower())[0].strip().replace(' ', '_')


def wall_role_from_tags(tags):
    """(role, variant_hint, status) from building:material; status mapped|unsupported|absent."""
    raw = _first_token((tags or {}).get('building:material') or (tags or {}).get('building:facade:material'))
    if not raw:
        return None, None, 'absent'
    if raw in WALL_MATERIAL:
        return WALL_MATERIAL[raw] + ('mapped',)
    return None, None, 'unsupported'


def roof_role_from_tags(tags, roof_shape=None):
    raw = _first_token((tags or {}).get('roof:material'))
    shape = str(roof_shape or (tags or {}).get('roof:shape') or '').strip().lower()
    flat = shape in FLAT_SHAPES
    if not raw:
        return None, None, 'absent'
    if raw not in ROOF_MATERIAL:
        return None, None, 'unsupported'
    role, hint = ROOF_MATERIAL[raw]
    if hint == 'flat_is_membrane' and flat:
        return 'membrane_flat', ('raw' if raw == 'concrete' else None), 'mapped'
    if raw == 'glass':
        return None, None, 'defer_v1_glass'
    return role, (None if hint == 'flat_is_membrane' else hint), 'mapped'


# ------------------------------------------------------------------------------------------------- resolution
def load_library(path=LIBRARY):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def resolve(library, region, use, kind, role):
    """Ordered asset ids for (region, use, kind, role) and how they were found.

    Order: palette[region][use][kind:role] -> palette[region]['*'] -> parent regions (same two steps)
    -> 'global' -> repeat with fallback.role[kind:role] (role substitution) until something matches.
    """
    key, pal, fb = f'{kind}:{role}', library['palette'], library['fallback']
    seen = []
    while key:
        r = region
        while r:
            for u in (use, '*'):
                ids = pal.get(r, {}).get(u, {}).get(key)
                if ids:
                    src = ('region' if r == region else 'parent:' + r) + ('' if u == use else '/any_use')
                    return list(ids), (src if key == f'{kind}:{role}' else f'role_fallback:{key}@{src}')
            r = fb['region'].get(r, 'global' if r != 'global' else None)
        seen.append(key)
        key = fb['role'].get(key)
    raise KeyError((region, use, kind, role, seen))


def _unit(identity, channel):
    return int.from_bytes(hashlib.sha256(f'{VERSION}/{identity}/{channel}'.encode()).digest()[:8], 'big') / 2 ** 64


def _weighted(identity, channel, items, weights):
    total = sum(weights)
    x = _unit(identity, channel) * total
    for item, w in zip(items, weights):
        x -= w
        if x < 0:
            return item
    return items[-1]


def _priors(library, region, use):
    pri, fb = library['priors'], library['fallback']['region']
    r = region
    while r:
        p = pri.get(r, {}).get(use) or pri.get(r, {}).get('*')
        if p:
            return p, r
        r = fb.get(r, 'global' if r != 'global' else None)
    return pri['global']['*'], 'global'


def _pick_asset(library, identity, kind, role, ids, hint):
    assets = library['assets']
    if hint:
        hinted = [a for a in ids if hint in assets[a]['variant']] or \
                 [a for a in library['role_index'].get(f'{kind}:{role}', []) if hint in assets[a]['variant']]
        if hinted:
            ids = hinted
    return _weighted(identity, kind + '_asset', ids, [1 / (i + 1) for i in range(len(ids))])


def _surface(library, identity, kind, region, use, role, hint, status, colour_raw):
    ids, how = resolve(library, region, use, kind, role)
    aid = _pick_asset(library, identity, kind, role, ids, hint)
    a = library['assets'][aid]
    tint = srgb_to_linear(colour_raw) if colour_raw else None
    tint_status = 'mapped' if tint else ('unsupported' if colour_raw else 'palette')
    if tint is None:
        tints = library['tints'].get(region, {}).get(f'{kind}:{role}') or library['tints']['global'].get(f'{kind}:{role}')
        tint = srgb_to_linear(_weighted(identity, kind + '_tint', tints, [1] * len(tints))) if tints else None
    return {'role': role, 'role_status': status, 'asset': aid, 'variant': a['variant'], 'resolved_from': how,
            'files': {k: v['path'] for k, v in a['files'].items()}, 'normal_convention': a['normal_convention'],
            'tile_m': a['tile_m'], 'albedo_gain': a['target_albedo_gain'], 'tint_carrier': a.get('tint_carrier', False),
            'tint_linear': tint, 'tint_status': tint_status,
            # mapped colour is trusted fully; palette tints only nudge the scan colour.
            'tint_confidence': 1.0 if tint_status == 'mapped' else (0.6 if a.get('tint_carrier') else 0.25),
            'seed': int(_unit(identity, kind + '_seed') * 2 ** 31)}


def select(library, building, region, *, height_m=None, area_m2=None, roof_shape=None, wall_weights=None, exclude_wall_roles=None,
           roof_role_hint=None):
    """Deterministic material_v2 records for one building (id + OSM tags).  Mapped tags always win.

    Optional regional-buildings-v1 hints (only used where the OSM tag is absent): wall_weights replaces the prior wall mix
    (landmark masonry), exclude_wall_roles drops roles from it (e.g. timber siding in dense urban cores), roof_role_hint
    fixes the pitched roof family (imagery reads clay tile)."""
    identity, tags = building['id'], building.get('tags', {}) or {}
    use = use_for(tags, height_m, area_m2)
    region = regional_context(region, use, height_m, tags)
    prior, prior_region = _priors(library, region, use)
    role, hint, status = wall_role_from_tags(tags)
    if role is None:
        weights = dict(wall_weights or prior['wall'])
        dropped = {r: w for r, w in weights.items() if r not in set(exclude_wall_roles or ())}
        weights = dropped or weights
        roles = list(weights); role = _weighted(identity, 'wall_role', roles, [weights[r] for r in roles])
        status = ('regional_prior' if not (wall_weights or exclude_wall_roles) else 'regional_buildings_v1_prior') if status == 'absent'             else 'unsupported_tag_then_regional_prior'
    wall = _surface(library, identity, 'wall', region, use, role, hint, status, tags.get('building:colour'))
    shape = str(roof_shape or tags.get('roof:shape') or '').strip().lower()
    if not shape:
        pre_role = roof_role_from_tags(tags, 'gabled')[0]
        if pre_role in PITCHED_ONLY:  # mapped material that only exists on pitched roofs fixes the form
            shape = 'conical' if str(tags.get('building', '')).lower() == 'hut' else 'gabled'
            shape_status = 'implied_by_mapped_roof_material'
        else:
            shape = 'gabled' if _unit(identity, 'roof_form') < prior['pitched_probability'] else 'flat'
            shape_status = 'regional_prior'
    else:
        shape_status = 'mapped'
    flat = shape in FLAT_SHAPES
    rrole, rhint, rstatus = roof_role_from_tags(tags, shape)
    if rrole is None and roof_role_hint and not flat:
        rrole, rstatus = roof_role_hint, 'regional_buildings_v1_hint'
    if rrole is None:
        table = prior['roof_flat' if flat else 'roof_pitched']
        roles = list(table); rrole = _weighted(identity, 'roof_role', roles, [table[r] for r in roles])
        rstatus = {'absent': 'regional_prior', 'defer_v1_glass': 'glass_kept_v1_then_regional_prior'}.get(rstatus, 'unsupported_tag_then_regional_prior')
    roof = _surface(library, identity, 'roof', region, use, rrole, rhint, rstatus, tags.get('roof:colour'))
    roof.update(shape=shape, shape_status=shape_status)
    if rhint == 'solar' or str(tags.get('generator:source', '')).lower() == 'solar':
        roof['overlay'] = 'SolarPanel003'
    ws = library['window_styles'].get(region) or library['window_styles']['global']
    win = {k: (_weighted(identity, 'win_' + k, v, [1] * len(v)) if isinstance(v, list) and v and isinstance(v[0], str) else v)
           for k, v in ws.items() if k not in ('shopfront_probability', 'note')}
    shop = ws.get('shopfront_probability', {}).get(use, 0.0)
    win['ground_floor_shopfront'] = _unit(identity, 'shopfront') < shop
    win['seed'] = int(_unit(identity, 'window_seed') * 2 ** 31)
    return {'schema_version': 1, 'model': VERSION, 'library': library['id'], 'region': region, 'prior_region': prior_region,
            'use': use, 'wall': wall, 'roof': roof, 'windows': win}


if __name__ == '__main__':
    import sys
    lib = load_library()
    lat, lon = float(sys.argv[1]), float(sys.argv[2])
    cc = sys.argv[3] if len(sys.argv) > 3 else None
    reg = region_for(lat, lon, cc)
    print(reg)
    print(json.dumps(select(lib, {'id': 'demo/1', 'tags': {'building': 'house'}}, reg), indent=1))
