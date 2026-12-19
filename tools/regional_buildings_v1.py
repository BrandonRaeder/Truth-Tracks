"""MIT. Regional building priors v1 (pure functions): roof forms, landmark typologies, urban-core evidence.

Decisions are generic and data-driven, never per place:
  * OSM tags first: roof:shape (incl. aliases), roof:material/roof:angle/roof:height, building / man_made / tower:type /
    historic / amenity=place_of_worship / religion.
  * Then the scene's architectural region (tools/building_library_v2.region_for_scene: Natural Earth country polygon +
    elevation, coarse boxes as fallback), the building use (building_library_v2.use_for), footprint shape/size, local urban
    density (building coverage around the building) and, where the imagery resolves the roof, its colour (terracotta /
    bright membrane votes).
  * Everything is deterministic per building id (sha256 channels); appearance priors, not surveyed roof forms.

    landmark(tags)                                   -> None | 'tower' | 'minaret' | 'religious' | 'historic'
    landmark_height(building, kind, region)          -> (height_m, source) for inferred heights only
    roof_form(building, region, ctx)                 -> dict(shape, angle_deg, source, evidence, role_hint)
    parapet_height(building, region, use, unit)      -> metres or None
    wall_weights(kind, region, prior_weights)        -> landmark wall-role weights (masonry families)
"""
from __future__ import annotations

import hashlib
import math
import re

VERSION = 'regional_buildings_v1'

SUPPORTED = ('flat', 'gabled', 'hipped', 'pyramidal', 'skillion')
# OSM roof:shape values the bounded geometry adapter cannot build exactly -> closest supported form.
ALIASES = {'half-hipped': 'hipped', 'half_hipped': 'hipped', 'side_hipped': 'hipped', 'mansard': 'hipped', 'crosspitched': 'hipped',
           'gambrel': 'gabled', 'saltbox': 'gabled', 'round': 'gabled', 'sawtooth': 'skillion', 'lean_to': 'skillion', 'shed': 'skillion',
           'cone': 'pyramidal', 'conical': 'pyramidal', 'onion': 'pyramidal', 'spire': 'pyramidal', 'tented': 'pyramidal',
           'dome': 'flat'}  # domes: no curved roof in this adapter; flat drum + parapet is less wrong than a pyramid
CANOPY = {'roof', 'carport', 'parking', 'grandstand', 'canopy', 'fuel_station'}

# --- region tables --------------------------------------------------------------------------------------------------
# Per region: pitched probability per use, pitched form weights, roof angle ranges (deg) per use class, flat-roof parapet
# height range (m; regions where flat concrete roofs carry a full parapet / roof terrace wall), and whether dense urban
# cores keep pitched roofs (historic European cores) or turn flat (Asian / American cores).
_P = dict  # readability
REGION_ROOFS = {
    'mediterranean_europe': _P(p=dict(house=.94, apartments=.85, commercial=.7, highrise=.25, industrial=.45, outbuilding=.85),
                               forms=dict(hipped=.5, gabled=.5), angle=dict(house=(17, 24), other=(15, 22), industrial=(8, 14)),
                               core_pitched=True, parapet=None),
    'western_europe': _P(p=dict(house=.95, apartments=.6, commercial=.45, highrise=.05, industrial=.35, outbuilding=.9),
                         forms=dict(gabled=.7, hipped=.3), angle=dict(house=(35, 48), other=(28, 40), industrial=(8, 15)),
                         core_pitched=True, parapet=None),
    'nordic_arctic': _P(p=dict(house=.96, apartments=.55, commercial=.4, highrise=.05, industrial=.5, outbuilding=.92),
                        forms=dict(gabled=.88, hipped=.12), angle=dict(house=(30, 42), other=(22, 32), industrial=(10, 18)),
                        core_pitched=True, parapet=None),
    'north_america_suburban': _P(p=dict(house=.93, apartments=.55, commercial=.15, highrise=0, industrial=.1, outbuilding=.85),
                                 forms=dict(gabled=.55, hipped=.45), angle=dict(house=(22, 35), other=(18, 27), industrial=(5, 10)),
                                 core_pitched=False, parapet=None),
    'north_america_downtown': _P(p=dict(house=.6, apartments=.1, commercial=.05, highrise=0, industrial=.05, outbuilding=.6),
                                 forms=dict(gabled=.6, hipped=.4), angle=dict(house=(22, 35), other=(18, 27), industrial=(5, 10)),
                                 core_pitched=False, parapet=None),
    'latin_america': _P(p=dict(house=.45, apartments=.1, commercial=.15, highrise=0, industrial=.6, outbuilding=.7),
                        forms=dict(gabled=.6, hipped=.4), angle=dict(house=(18, 28), other=(15, 24), industrial=(6, 12)),
                        core_pitched=False, parapet=(.8, 1.1)),
    'middle_east_north_africa': _P(p=dict(house=.06, apartments=.02, commercial=.03, highrise=0, industrial=.4, outbuilding=.15),
                                   forms=dict(gabled=.6, hipped=.4), angle=dict(house=(18, 25), other=(15, 22), industrial=(6, 12)),
                                   core_pitched=False, parapet=(.9, 1.3)),
    'middle_east_gulf': _P(p=dict(house=.02, apartments=.01, commercial=.02, highrise=0, industrial=.35, outbuilding=.1),
                           forms=dict(gabled=.7, hipped=.3), angle=dict(house=(15, 22), other=(12, 20), industrial=(5, 10)),
                           core_pitched=False, parapet=(1.0, 1.5)),
    'sub_saharan_africa': _P(p=dict(house=.82, apartments=.2, commercial=.3, highrise=0, industrial=.75, outbuilding=.85),
                             forms=dict(hipped=.5, gabled=.5), angle=dict(house=(15, 25), other=(12, 20), industrial=(6, 12)),
                             core_pitched=False, parapet=(.6, 1.0)),
    'south_asia': _P(p=dict(house=.3, apartments=.05, commercial=.05, highrise=0, industrial=.7, outbuilding=.8),
                     forms=dict(gabled=.6, hipped=.4), angle=dict(house=(18, 26), other=(15, 22), industrial=(6, 12)),
                     core_pitched=False, parapet=(.9, 1.2)),
    'southeast_asia': _P(p=dict(house=.72, apartments=.18, commercial=.12, highrise=0, industrial=.85, outbuilding=.85),
                         forms=dict(gabled=.5, hipped=.5), angle=dict(house=(22, 32), other=(18, 28), industrial=(6, 12)),
                         core_pitched=False, parapet=(.9, 1.2)),
    'himalaya_high_asia': _P(p=dict(house=.86, apartments=.75, commercial=.75, highrise=.2, industrial=.8, outbuilding=.85),
                             forms=dict(gabled=.72, hipped=.28), angle=dict(house=(14, 22), other=(12, 20), industrial=(8, 14)),
                             core_pitched=True, parapet=(.5, .9)),
    'east_asia': _P(p=dict(house=.72, apartments=.05, commercial=.06, highrise=0, industrial=.45, outbuilding=.8),
                    forms=dict(gabled=.65, hipped=.35), angle=dict(house=(22, 30), other=(18, 26), industrial=(6, 12)),
                    core_pitched=False, parapet=(.6, 1.0)),
    'japan': _P(p=dict(house=.92, apartments=.06, commercial=.07, highrise=0, industrial=.55, outbuilding=.85),
                forms=dict(hipped=.45, gabled=.55), angle=dict(house=(20, 30), other=(18, 26), industrial=(6, 12)),
                core_pitched=False, parapet=(.6, 1.0)),
    'australia_oceania': _P(p=dict(house=.95, apartments=.4, commercial=.45, highrise=0, industrial=.85, outbuilding=.9),
                            forms=dict(hipped=.62, gabled=.26, skillion=.12), angle=dict(house=(18, 25), other=(5, 12), industrial=(5, 10)),
                            core_pitched=False, parapet=None),
    'global': _P(p=dict(house=.7, apartments=.3, commercial=.2, highrise=0, industrial=.4, outbuilding=.75),
                 forms=dict(gabled=.6, hipped=.4), angle=dict(house=(20, 32), other=(15, 25), industrial=(6, 12)),
                 core_pitched=False, parapet=None),
}
ARID_FLAT = {'south_asia', 'himalaya_high_asia', 'latin_america', 'east_asia', 'sub_saharan_africa'}  # dry climates: flat earth/RCC roofs

# --- landmarks ------------------------------------------------------------------------------------------------------
RELIGIOUS = {'church', 'cathedral', 'chapel', 'basilica', 'mosque', 'temple', 'shrine', 'synagogue', 'monastery', 'pagoda',
             'stupa', 'gurdwara', 'religious', 'convent', 'abbey'}
HISTORIC_BUILDINGS = {'castle', 'palace', 'fort', 'fortress', 'manor', 'city_gate', 'tower', 'monastery', 'citadel'}
TOWER_TYPES_MASONRY = {'bell_tower', 'defensive', 'clock', 'minaret', 'watchtower', 'observation', 'campanile', 'church', 'belfry',
                       'fortified', 'city_gate', 'historic'}


def unit(identity, channel):
    return int.from_bytes(hashlib.sha256(f'{VERSION}/{identity}/{channel}'.encode()).digest()[:8], 'big') / 2 ** 64


def pick(identity, channel, weights):
    total = sum(weights.values()) or 1.0
    x = unit(identity, channel) * total
    for k, w in weights.items():
        x -= w
        if x < 0:
            return k
    return list(weights)[-1]


def _num(v):
    m = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*(m)?\s*', str(v)) if v is not None else None
    return float(m[1]) if m else None


def _low(tags, key):
    return str((tags or {}).get(key, '')).strip().lower()


def landmark(tags):
    """Landmark typology from OSM tags (None for ordinary buildings)."""
    tags = tags or {}
    building, man_made, ttype = _low(tags, 'building'), _low(tags, 'man_made'), _low(tags, 'tower:type')
    historic = _low(tags, 'historic')
    if building == 'minaret' or ttype == 'minaret':
        return 'minaret'
    if building in ('tower', 'bell_tower', 'campanile') or ttype in TOWER_TYPES_MASONRY or historic == 'tower' or \
            (man_made == 'tower' and ttype not in ('communication', 'lighting', 'cooling', 'radar', 'monitoring', 'transmission')
             and _low(tags, 'tower:construction') not in ('lattice', 'guyed_mast', 'freestanding_steel')):
        return 'tower'
    if building in RELIGIOUS or _low(tags, 'amenity') == 'place_of_worship':
        return 'religious'
    if building in HISTORIC_BUILDINGS or historic in HISTORIC_BUILDINGS | {'building', 'church', 'heritage', 'yes', 'monument'}:
        if historic in ('church',) and building in ('yes', ''):
            return 'religious'
        return 'historic'
    return None


def _obb(points):
    from shapely.geometry import Polygon
    poly = Polygon([p[:2] for p in points])
    rect = list(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    sides = sorted(math.dist(rect[i], rect[(i + 1) % 4]) for i in range(2))
    return poly, sides[0], sides[1]


def landmark_height(building, kind, region):
    """Inferred-only height prior for landmarks (mapped height / levels are never changed)."""
    if building.get('height_source') not in ('inferred', None):
        return None, None
    tags = building.get('tags') or {}
    poly, short, long_ = _obb(building['footprint'])
    area = poly.area
    u = unit(building['id'], 'landmark_h')
    if kind in ('tower', 'minaret'):
        if area > 400:  # a 'tower' this wide is a keep/palace block, not a slender tower
            return round(min(30.0, 14 + 0.25 * math.sqrt(area)), 2), 'landmark_prior_v1:tower_block'
        ratio = 6.5 if kind == 'minaret' else 4.2
        return round(min(55.0, max(14.0, ratio * short * (0.85 + 0.3 * u))), 2), 'landmark_prior_v1:tower_slenderness'
    if kind == 'religious':
        b = _low(tags, 'building')
        if b in ('chapel', 'shrine') or area < 120:
            return round(min(12.0, max(5.0, 0.45 * math.sqrt(area) + 3)), 2), 'landmark_prior_v1:chapel'
        if b in ('mosque',) or _low(tags, 'religion') == 'muslim':
            return round(min(18.0, max(7.0, 0.3 * math.sqrt(area) + 4)), 2), 'landmark_prior_v1:prayer_hall'
        big = 1.25 if b in ('cathedral', 'basilica') else 1.0
        return round(min(34.0, max(9.0, (0.5 * math.sqrt(area) + 4) * big)), 2), 'landmark_prior_v1:nave'
    if kind == 'historic':
        storey = 3.9 if region in ('mediterranean_europe', 'western_europe', 'latin_america') else 3.4
        floors = 3 + (u < 0.45) + (u < 0.12) if area >= 150 else 2 + (u < 0.4)
        return round(floors * storey, 2), 'landmark_prior_v1:historic_storeys'
    return None, None


def landmark_roof(building, kind, region):
    tags = building.get('tags') or {}
    b = _low(tags, 'building'); ttype = _low(tags, 'tower:type'); religion = _low(tags, 'religion')
    asian = region in ('east_asia', 'japan', 'southeast_asia', 'south_asia', 'himalaya_high_asia')
    if kind == 'minaret':
        return 'pyramidal', 58.0
    if kind == 'tower':
        if ttype in ('bell_tower', 'clock', 'campanile', 'belfry', 'church'):
            return 'pyramidal', 32.0 if region in ('mediterranean_europe', 'latin_america') else 55.0
        return 'flat', None  # defensive / watch towers: crenellated flat top (parapet modules)
    if kind == 'religious':
        if b == 'mosque' or religion == 'muslim':
            return 'flat', None
        if b in ('pagoda', 'temple', 'shrine', 'monastery') and asian or religion in ('buddhist', 'shinto', 'hindu', 'taoist'):
            return ('pyramidal', 40.0) if b in ('stupa', 'pagoda') else ('hipped', 32.0)
        if b == 'stupa':
            return 'pyramidal', 45.0
        steep = {'mediterranean_europe': 24.0, 'latin_america': 26.0, 'middle_east_north_africa': 24.0}.get(region, 42.0)
        return 'gabled', steep
    return None, None


def parapet_height(building, region, use, flat):
    """Raised parapet / roof-terrace wall height on flat roofs of regions where it is the norm (m), else None."""
    if not flat:
        return None
    lo_hi = REGION_ROOFS.get(region, REGION_ROOFS['global'])['parapet']
    if not lo_hi or use in ('industrial', 'outbuilding'):
        return None
    lo, hi = lo_hi
    return round(lo + (hi - lo) * unit(building['id'], 'parapet'), 3)


def wall_weights(kind, prior_weights):
    """Masonry families for landmarks; keeps the regional mix of stone/brick/render/earth, boosts stone and brick."""
    keep = {'stone': 2.5, 'brick': 2.5, 'stucco': 0.35, 'adobe': 1.0}
    w = {r: float(v) * keep[r] for r, v in (prior_weights or {}).items() if r in keep and v > 0}
    if kind in ('tower', 'minaret', 'religious'):
        w.setdefault('stone', 0.5); w.setdefault('brick', 0.3)
    return w or {'stone': 0.6, 'brick': 0.4}


def is_convex(points, tol=1e-6):
    from shapely.geometry import Polygon
    p = Polygon([q[:2] for q in points])
    return p.is_valid and abs(p.convex_hull.area - p.area) <= max(tol, 0.01 * p.area)


def terracotta(rgb):
    """Imagery roof colour that reads as fired clay tile (linear RGB)."""
    r, g, b = rgb
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return r > 1.3 * g and g > 0.85 * b and r > 1.6 * b and 0.03 <= y <= 0.4


def membrane_like(rgb):
    r, g, b = rgb
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    sat = (max(rgb) - min(rgb)) / max(max(rgb), 1e-4)
    return y >= 0.4 and sat < 0.12


def roof_form(building, region, ctx):
    """Roof form decision. ctx: use, urban_core (bool), arid (bool), imagery (sample dict or None), landmark kind."""
    tags = building.get('tags') or {}
    bid = building['id']
    table = REGION_ROOFS.get(region, REGION_ROOFS['global'])
    mapped = _low(tags, 'roof:shape')
    angle_tag = _num(tags.get('roof:angle'))
    use = ctx.get('use') or 'house'
    ang_key = 'house' if use == 'house' else 'industrial' if use in ('industrial',) else 'other'
    lo, hi = table['angle'][ang_key]
    angle = angle_tag or round(lo + (hi - lo) * unit(bid, 'angle'), 1)
    evidence = []
    if mapped:
        shape = mapped if mapped in SUPPORTED else ALIASES.get(mapped)
        if shape:
            if shape != mapped:
                evidence.append(f'roof:shape={mapped} approximated as {shape}')
            return dict(shape=shape, angle_deg=None if shape == 'flat' else angle, source='osm_roof_shape', evidence=evidence, role_hint=None)
        evidence.append(f'roof:shape={mapped} unsupported; regional prior')
    kind = ctx.get('landmark')
    if kind:
        shape, a = landmark_roof(building, kind, region)
        if shape:
            return dict(shape=shape, angle_deg=a if shape != 'flat' else None, source='landmark_v1:' + kind, evidence=evidence, role_hint=None)
    if _low(tags, 'building') in CANOPY:
        return dict(shape='flat', angle_deg=None, source='canopy_type', evidence=evidence, role_hint=None)
    role_hint = None
    import building_library_v2 as lib2
    mapped_role = lib2.roof_role_from_tags(tags, 'gabled')[0]
    p = table['p'].get(use, table['p']['house'])
    source = 'regional_prior'
    if mapped_role in lib2.PITCHED_ONLY:
        p = 0.97; source = 'implied_by_roof_material'
    else:
        h = float(building.get('height_m') or 6)
        poly, short, long_ = _obb(building['footprint'])
        area = poly.area
        if h >= 16 or _num(tags.get('building:levels')) and _num(tags.get('building:levels')) >= 5:
            p *= 0.7 if table['core_pitched'] else 0.2; evidence.append('tall: fewer pitched roofs')
        if area > 2500 and use != 'industrial':
            p *= 0.35; evidence.append('large footprint')
        if ctx.get('urban_core') and not table['core_pitched']:
            p *= 0.45; evidence.append('dense urban core: flat roofs dominate')
        if ctx.get('arid') and region in ARID_FLAT:
            p *= 0.3; evidence.append('arid climate: flat earth/concrete roofs')
        img = ctx.get('imagery')
        if img and img.get('reliable') and img.get('rgb'):
            if terracotta(img['rgb']):
                p = max(p, 0.9); role_hint = 'clay_tile'; source = 'imagery_terracotta+regional_prior'; evidence.append('imagery roof colour reads as clay tile')
            elif membrane_like(img['rgb']) and not img.get('coarse'):
                p *= 0.4; evidence.append('imagery roof colour reads as bright membrane')
    if unit(bid, 'pitched') >= p:
        return dict(shape='flat', angle_deg=None, source=source, evidence=evidence, role_hint=None, p=round(p, 3))
    forms = dict(table['forms'])
    if use == 'industrial':
        forms = {'gabled': 0.8, 'skillion': 0.2}
    shape = pick(bid, 'form', forms)
    poly, short, long_ = _obb(building['footprint'])
    if shape in ('hipped', 'pyramidal') and (not is_convex(building['footprint']) or len(building['footprint']) > 32):
        shape = 'gabled'; evidence.append('concave/complex footprint: gable')
    if shape == 'hipped' and long_ > 3.2 * short:
        shape = 'gabled'; evidence.append('long narrow footprint: gable')
    if shape == 'skillion' and short > 14:
        shape = 'gabled'
    return dict(shape=shape, angle_deg=angle if shape != 'skillion' else min(angle, 12.0), source=source, evidence=evidence,
                role_hint=role_hint, p=round(p, 3))
