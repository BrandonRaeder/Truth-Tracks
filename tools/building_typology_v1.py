"""MIT. Building typology v1: OSM tags + height + footprint -> facade/glazing/rooftop appearance (pure functions).

    classify(building, region)                 -> (typology, evidence)
    glazing(building, typology, region)        -> per-building glazing/spandrel/mullion parameters
    wall_roles(typology, region, library_prior)-> allowed wall role weights (geometric windows never get facade atlases)
    storefronts(building, typology, roads)     -> converts street-facing ground-floor windows to storefront glazing
    rooftop(building, typology, glass)         -> mechanical penthouse / crown modules; HVAC inside them removed
    awnings(building, typology)                -> fabric awnings above storefronts

Everything is deterministic from the building id (sha256 channels), so derived scenes reproduce exactly.
Appearance is plausible inference, not surveyed: OSM building:colour / building:material win where mapped.
"""
from __future__ import annotations

import colorsys
import hashlib
import math
import re

VERSION = 'building_typology_v1'
TOWER_M, MIDRISE_M = 35.0, 12.0
RESIDENTIAL = {'apartments', 'residential', 'dormitory', 'flats', 'hotel'}
HOUSES = {'house', 'detached', 'semidetached_house', 'semi', 'terrace', 'bungalow', 'villa', 'cabin', 'farm', 'hut', 'static_caravan'}
INDUSTRIAL = {'industrial', 'warehouse', 'manufacture', 'factory', 'hangar', 'depot', 'service', 'storage_tank'}
CIVIC = {'civic', 'public', 'school', 'university', 'college', 'hospital', 'church', 'cathedral', 'chapel', 'mosque', 'temple', 'synagogue',
         'government', 'townhall', 'museum', 'library', 'fire_station', 'train_station', 'transportation', 'kindergarten'}
RETAIL = {'retail', 'commercial', 'office', 'supermarket', 'kiosk', 'yes', 'mixed_use'}

# Glazing families (linear RGB). tint: transmitted body colour; metal: coating reflectivity; interior: visible room level.
GLASS = {
    'blue_reflective': dict(tint=(0.30, 0.46, 0.62), metal=0.5, interior=0.45),
    'green_lowe': dict(tint=(0.36, 0.56, 0.52), metal=0.35, interior=0.7),
    'neutral_grey': dict(tint=(0.36, 0.39, 0.41), metal=0.3, interior=0.75),
    'bronze': dict(tint=(0.52, 0.39, 0.27), metal=0.45, interior=0.5),
    'silver_mirror': dict(tint=(0.56, 0.6, 0.63), metal=0.75, interior=0.15),
    'dark_tint': dict(tint=(0.16, 0.18, 0.21), metal=0.35, interior=0.4),
    'clear': dict(tint=(0.62, 0.7, 0.72), metal=0.08, interior=1.0),
}
MULLIONS = {'silver': (0.5, 0.52, 0.53), 'dark_bronze': (0.055, 0.042, 0.032), 'black': (0.022, 0.022, 0.024), 'white': (0.68, 0.68, 0.66),
            'champagne': (0.46, 0.4, 0.3)}
SPANDRELS = {'light_grey': (0.5, 0.51, 0.5), 'white': (0.68, 0.68, 0.65), 'charcoal': (0.05, 0.055, 0.06), 'bronze': (0.17, 0.12, 0.08),
             'sand': (0.5, 0.42, 0.3)}
AWNINGS = [(0.08, 0.17, 0.09), (0.32, 0.04, 0.035), (0.03, 0.05, 0.12), (0.025, 0.025, 0.027), (0.45, 0.36, 0.22), (0.2, 0.2, 0.19)]


def unit(identity, channel):
    return int.from_bytes(hashlib.sha256(f'{VERSION}/{identity}/{channel}'.encode()).digest()[:8], 'big') / 2 ** 64


def pick(identity, channel, weights):
    items = list(weights); total = sum(weights.values()); x = unit(identity, channel) * total
    for k in items:
        x -= weights[k]
        if x < 0:
            return k
    return items[-1]


def _num(v):
    m = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*', str(v)) if v is not None else None
    return float(m[1]) if m else None


def area(points):
    return abs(sum(points[i][0] * points[(i + 1) % len(points)][1] - points[(i + 1) % len(points)][0] * points[i][1] for i in range(len(points)))) / 2


def srgb_hex_linear(value):
    import building_library_v2 as lib2
    return lib2.srgb_to_linear(value) if value else None


def classify(building, region):
    tags = building.get('tags') or {}
    f = building.get('facade_detail') or {}
    kind = str(tags.get('building', 'yes')).lower()
    use = f.get('use')
    h = float(building.get('height_m') or 0)
    floors = int(f.get('floors') or 1)
    a = area(building.get('footprint') or [[0, 0], [0, 0], [0, 0]])
    shop = any(k in tags for k in ('shop', 'amenity', 'brand', 'cuisine')) or kind in {'retail', 'commercial', 'mixed_use', 'supermarket'}
    ev = dict(building=kind, height_m=h, floors=floors, footprint_m2=round(a, 1), facade_system=f.get('system'), shop_tags=shop)
    if use in ('canopy', 'parking', 'garage'):
        return 'utility', ev
    landmark = (f.get('landmark_v1') or {}).get('kind')
    if landmark:  # regional buildings v1: towers, places of worship, historic masonry -> never office/curtain towers
        ev['landmark'] = landmark
        return 'landmark', ev
    residential = kind in RESIDENTIAL or str(tags.get('building:use', '')).lower() in RESIDENTIAL or use == 'residential'
    if h >= TOWER_M or floors >= 11:
        if f.get('system') == 'curtain_wall':
            return 'curtain_tower', ev
        return ('residential_tower' if residential else 'office_tower'), ev
    if use == 'industrial' or kind in INDUSTRIAL or (a > 2500 and h < 14 and not shop and kind not in CIVIC):
        return 'warehouse', ev
    if kind in CIVIC:
        return 'civic', ev
    if h >= MIDRISE_M or floors >= 4:
        if f.get('system') == 'curtain_wall':
            return 'curtain_tower', ev
        return ('midrise_residential' if residential else 'midrise_commercial'), ev
    if kind in HOUSES or (residential and a < 450) or (kind == 'yes' and a < 250 and not shop):
        return 'house', ev
    return ('lowrise_residential' if residential else 'lowrise_commercial'), ev


# Wall role weights per typology (used when OSM building:material is absent). Geometric windows already exist on these
# walls, so photographic facade atlases (glass_curtain) are excluded everywhere; towers never get siding/corrugated metal.
TYPOLOGY_WALLS = {
    'curtain_tower': {'concrete': 1.0},
    'office_tower': {'concrete': 0.5, 'stone': 0.35, 'brick': 0.15},
    'residential_tower': {'concrete': 0.45, 'brick': 0.35, 'stucco': 0.2},
    'midrise_commercial': {'brick': 0.45, 'stone': 0.2, 'concrete': 0.35},
    'midrise_residential': {'brick': 0.5, 'stucco': 0.3, 'concrete': 0.2},
    'lowrise_commercial': {'brick': 0.5, 'stucco': 0.35, 'concrete': 0.15},
    'civic': {'stone': 0.5, 'brick': 0.35, 'concrete': 0.15},
    'warehouse': {'metal_corrugated': 0.5, 'concrete': 0.5},
}
TYPOLOGY_WALLS['landmark'] = {'stone': 0.5, 'brick': 0.35, 'stucco': 0.15}
FORBIDDEN = {'glass_curtain'}
LANDMARK_ALLOWED = {'stone', 'brick', 'stucco', 'adobe'}
TOWER_FORBIDDEN = {'glass_curtain', 'wood_siding', 'metal_corrugated', 'adobe'}


def wall_roles(typology, region, prior_weights):
    """Role weights. North-American stock follows the typology table; elsewhere the regional prior is kept but filtered."""
    if typology == 'landmark':  # masonry families only (regional mix kept)
        kept = {r: w for r, w in (prior_weights or {}).items() if r in LANDMARK_ALLOWED and w > 0}
        return kept or dict(TYPOLOGY_WALLS['landmark'])
    tall = typology in ('curtain_tower', 'office_tower', 'residential_tower', 'midrise_commercial', 'midrise_residential', 'civic')
    bad = TOWER_FORBIDDEN if tall else FORBIDDEN
    if typology in TYPOLOGY_WALLS and region.startswith('north_america'):
        return dict(TYPOLOGY_WALLS[typology])
    kept = {r: w for r, w in (prior_weights or {}).items() if r not in bad and w > 0}
    if typology == 'curtain_tower':
        return {'concrete': 1.0}
    return kept or dict(TYPOLOGY_WALLS.get(typology, {'stucco': 1.0}))


def _hue_family(rgb):
    """Map an OSM facade colour onto a glazing family + spandrel colour."""
    r, g, b = (max(0.0, min(1.0, c)) ** (1 / 2.2) for c in rgb)
    hh, ll, ss = colorsys.rgb_to_hls(r, g, b)
    if ss < 0.15:
        return ('silver_mirror' if ll > 0.6 else 'neutral_grey' if ll > 0.3 else 'dark_tint'), None
    if 0.45 < hh < 0.75:
        return 'blue_reflective', None
    if 0.2 < hh <= 0.45:
        return 'green_lowe', None
    if ll > 0.55:  # light warm (tan, wheat): light stone/precast spandrel bands with neutral glass
        return 'neutral_grey', tuple(rgb)
    return ('bronze' if ll > 0.2 else 'dark_tint'), None


def glazing(building, typology, region):
    """Per-building glazing parameters for native reflective glazing (curtain panes and punched windows)."""
    bid = building['id']; tags = building.get('tags') or {}
    f = building.get('facade_detail') or {}
    if typology in ('utility', 'house', 'lowrise_residential', 'warehouse', 'landmark'):
        return None
    colour = srgb_hex_linear(tags.get('building:colour'))
    spandrel_rgb = None; source = 'regional_prior'
    if typology == 'curtain_tower':
        fam = pick(bid, 'glass_family', {'blue_reflective': 0.3, 'green_lowe': 0.2, 'neutral_grey': 0.2, 'silver_mirror': 0.12, 'bronze': 0.08, 'dark_tint': 0.1})
        if colour:
            fam, spandrel_rgb = _hue_family(colour); source = 'osm_building_colour'
        spandrel = pick(bid, 'spandrel', {0.0: 0.3, 0.24: 0.3, 0.3: 0.25, 0.38: 0.15})
        if spandrel_rgb is not None:
            spandrel = max(spandrel, 0.3)
        if spandrel_rgb is None:
            sp = pick(bid, 'spandrel_colour', {'match': 0.35, 'light_grey': 0.2, 'white': 0.15, 'charcoal': 0.15, 'bronze': 0.08, 'sand': 0.07})
            spandrel_rgb = tuple(c * 0.3 for c in GLASS[fam]['tint']) if sp == 'match' else SPANDRELS[sp]
        mullion = pick(bid, 'mullion', {'silver': 0.4, 'dark_bronze': 0.2, 'black': 0.2, 'white': 0.1, 'champagne': 0.1})
    else:
        office = typology in ('office_tower', 'midrise_commercial', 'civic', 'lowrise_commercial')
        table = ({'neutral_grey': 0.35, 'bronze': 0.2, 'blue_reflective': 0.2, 'dark_tint': 0.15, 'green_lowe': 0.1} if office else
                 {'clear': 0.45, 'green_lowe': 0.3, 'neutral_grey': 0.25})
        if region in ('nordic_arctic', 'western_europe', 'mediterranean_europe'):
            table = {'clear': 0.6, 'neutral_grey': 0.4}
        fam = pick(bid, 'glass_family', table)
        spandrel, spandrel_rgb, mullion = 0.0, (0.3, 0.3, 0.3), 'black'
    g = GLASS[fam]
    floor_h = float(f.get('floor_height_m') or 3.5)
    jitter = 0.85 + 0.3 * unit(bid, 'glass_jitter')
    return dict(family=fam, source=source, tint=[round(c * jitter if c * jitter < 1 else c, 4) for c in g['tint']], metal=g['metal'],
                interior=g['interior'], spandrel=spandrel, spandrel_rgb=[round(c, 4) for c in spandrel_rgb],
                mullion=mullion, mullion_rgb=list(MULLIONS[mullion]), room_depth_m=round(3.5 + 2.0 * unit(bid, 'room_depth'), 2),
                # ground floor keeps the thin glass + modelled rooms (street-level depth); upper floors use reflective glazing
                reflective_min_z_m=round(0.85 * floor_h, 3))


# ------------------------------------------------------------------------------------------------- storefronts
STOREFRONT_TYPES = {'lowrise_commercial': 1.0, 'midrise_commercial': 0.9, 'office_tower': 0.75, 'residential_tower': 0.5,
                    'midrise_residential': 0.45, 'civic': 0.2}


def street_edges(building, roads_tree, roads_geoms, max_dist=28.0):
    """Indices of wall edges whose outward normal faces a road within max_dist (shapely STRtree)."""
    from shapely.geometry import Point
    ring = building['roof_detail']['wall_ring']; out = set()
    for i, a in enumerate(ring):
        b = ring[(i + 1) % len(ring)]; dx, dy = b[0] - a[0], b[1] - a[1]; L = math.hypot(dx, dy)
        if L < 4:
            continue
        n = (dy / L, -dx / L); mid = Point((a[0] + b[0]) / 2 + n[0] * 0.5, (a[1] + b[1]) / 2 + n[1] * 0.5)
        if roads_tree is None:
            continue
        road = roads_geoms[roads_tree.nearest(mid)]
        d = mid.distance(road)
        if d > max_dist:
            continue
        from shapely.ops import nearest_points
        near = nearest_points(mid, road)[1]
        if (near.x - mid.x) * n[0] + (near.y - mid.y) * n[1] > -0.5:
            out.add(i)
    return out


def storefronts(building, typology, faces):
    """Replace ground-floor windows on street edges with storefront glazing (kind 'curtain', flagged storefront).

    Openings stay non-overlapping and inside the wall; storefront rooms span the bay (scene validator bounds hold).
    Returns the number of storefront openings (0 when already applied: idempotent)."""
    f = building['facade_detail']; bid = building['id']
    if any(o.get('storefront') for e in f['edges'] for o in e['openings']):
        return sum(1 for e in f['edges'] for o in e['openings'] if o.get('storefront'))
    p = STOREFRONT_TYPES.get(typology, 0.0)
    tags = building.get('tags') or {}
    if not (any(k in tags for k in ('shop', 'amenity', 'brand', 'cuisine')) or str(tags.get('building', '')).lower() in ('retail', 'commercial', 'mixed_use', 'supermarket', 'office', 'hotel')):
        p *= 0.3  # untagged 'yes' buildings: storefronts only occasionally
    if p <= 0 or unit(bid, 'storefront') >= p or f.get('system') == 'curtain_wall':
        return 0
    floor_h = float(f.get('floor_height_m') or 3.5)
    if floor_h < 2.8:
        return 0
    count = 0
    for i in sorted(faces):
        e = f['edges'][i]; L = e['length_m']; top = min(e['top_a_m'], e['top_b_m'])
        ground = sorted([o for o in e['openings'] if o['z0'] < floor_h * 0.9], key=lambda o: o['x0'])
        if not any(o['kind'] == 'window' for o in ground):
            continue
        z0, z1 = 0.45, min(floor_h - 0.45, 3.4, top - 0.3)
        if z1 - z0 < 1.6:
            continue
        keep = [o for o in e['openings'] if o['z0'] >= floor_h * 0.9]
        new = []
        for j, o in enumerate(ground):
            if o['kind'] != 'window':
                new.append(o); continue
            prev_end = max([g['x1'] for g in ground[:j] if g['kind'] != 'window'] + [n['x1'] for n in new] + [0.0])
            nxt = [g['x0'] for g in ground[j + 1:] if g['kind'] != 'window']
            next_start = min(nxt + [L])
            x0 = max(prev_end + 0.4, 0.45, o['x0'] - 0.55)
            x1 = min(next_start - 0.4, L - 0.45, o['x1'] + 0.55)
            # leave a pier to the next window's storefront
            if j + 1 < len(ground) and ground[j + 1]['kind'] == 'window':
                x1 = min(x1, (o['x1'] + ground[j + 1]['x0']) / 2 - 0.2)
            if x1 - x0 < 1.2:
                new.append(o); continue
            room = dict(x0=round(x0, 4), x1=round(x1, 4), z0=0.025, z1=round(min(floor_h - 0.05, top), 4), depth_m=4.5, variant=0, owner=True)
            new.append(dict(x0=round(x0, 4), x1=round(x1, 4), z0=z0, z1=round(z1, 4), kind='curtain', storefront=True, room=room))
            count += 1
        e['openings'] = sorted(new + keep, key=lambda o: (o['z0'], o['x0']))
    return count


def _ring_frame(ring, i):
    a, b = ring[i], ring[(i + 1) % len(ring)]
    dx, dy = b[0] - a[0], b[1] - a[1]; L = math.hypot(dx, dy)
    return a, (dx / L, dy / L), (dy / L, -dx / L), L


def awnings(building, typology):
    """Fabric awnings over a deterministic subset of storefronts (box modules: bottom-centre anchored, metres)."""
    bid = building['id']; f = building['facade_detail']
    if unit(bid, 'awning') > (0.55 if typology == 'lowrise_commercial' else 0.35):
        return []
    colour = AWNINGS[int(unit(bid, 'awning_colour') * len(AWNINGS)) % len(AWNINGS)]
    ring = building['roof_detail']['wall_ring']; mods = []
    for i, e in enumerate(f['edges']):
        a, t, n, L = _ring_frame(ring, i)
        for o in e['openings']:
            if not o.get('storefront'):
                continue
            w = o['x1'] - o['x0'] + 0.3; c = (o['x0'] + o['x1']) / 2; depth = 1.3
            x = a[0] + t[0] * c + n[0] * depth / 2; y = a[1] + t[1] * c + n[1] * depth / 2
            mods.append(dict(position_m=[round(x, 3), round(y, 3), round(o['z1'] + 0.12, 3)], yaw_degrees=round(math.degrees(math.atan2(t[1], t[0])), 3),
                             roll_degrees=-14.0, scale=[round(w, 3), depth, 0.06], rgb=list(colour), roughness=0.85, metallic=0.0, louvre=0.0, role='awning'))
    return mods


def rooftop(building, typology, glass):
    """Mechanical penthouse (+ crown on very tall towers) on flat roofs; returns (modules, removed roof furnishing count)."""
    from shapely.geometry import Polygon, Point
    from shapely import affinity
    bid = building['id']; f = building['facade_detail']; h = float(building.get('height_m') or 0)
    roof = building.get('roof_detail') or {}
    if roof.get('shape') not in ('flat', None) or typology not in ('curtain_tower', 'office_tower', 'residential_tower', 'midrise_commercial', 'midrise_residential', 'civic'):
        return [], 0
    p = 0.9 if typology.endswith('tower') else 0.45
    if h < 20 or unit(bid, 'penthouse') > p:
        return [], 0
    poly = Polygon([q[:2] for q in roof['wall_ring']])
    if not poly.is_valid or poly.area < 150:
        return [], 0
    obb = poly.minimum_rotated_rectangle
    xs = list(obb.exterior.coords)[:4]
    e0 = (xs[1][0] - xs[0][0], xs[1][1] - xs[0][1]); e1 = (xs[2][0] - xs[1][0], xs[2][1] - xs[1][1])
    l0, l1 = math.hypot(*e0), math.hypot(*e1)
    yaw = math.degrees(math.atan2(e0[1], e0[0]))
    frac = 0.32 + 0.2 * unit(bid, 'penthouse_size')
    sx, sy = min(30.0, max(4.0, l0 * frac)), min(22.0, max(4.0, l1 * frac))
    inner = poly.buffer(-1.8)
    centre = obb.centroid
    if not inner.contains(centre):
        centre = inner.representative_point() if not inner.is_empty else None
    if centre is None:
        return [], 0
    box = None
    for _ in range(6):
        cand = affinity.rotate(Polygon([(-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)]), yaw, origin=(0, 0))
        cand = affinity.translate(cand, centre.x, centre.y)
        if inner.contains(cand):
            box = cand; break
        sx *= 0.8; sy *= 0.8
        if min(sx, sy) < 3.5:
            break
    if box is None:
        return [], 0
    eaves = float(roof.get('eaves_height_m') or h)
    ph = round(3.6 + min(3.5, h / 60) + 1.2 * unit(bid, 'penthouse_h'), 2)
    if glass and typology == 'curtain_tower':
        rgb = [round(min(0.36, c * 0.8 + 0.02), 4) for c in glass['spandrel_rgb']]
    else:  # weathered painted metal / precast screens (mid albedo; bright white boxes read as toys from altitude)
        rgb = [round(v, 4) for v in pick(bid, 'penthouse_rgb', {(0.28, 0.28, 0.27): 0.4, (0.2, 0.21, 0.21): 0.3, (0.34, 0.32, 0.29): 0.3})]
    mods = [dict(position_m=[round(centre.x, 3), round(centre.y, 3), round(eaves, 3)], yaw_degrees=round(yaw, 3), roll_degrees=0.0,
                 scale=[round(sx, 3), round(sy, 3), ph], rgb=rgb, roughness=0.75, metallic=0.1, louvre=1.0, role='penthouse')]
    if h >= 100 and unit(bid, 'crown') < 0.7:
        mods.append(dict(position_m=[round(centre.x, 3), round(centre.y, 3), round(eaves + ph, 3)], yaw_degrees=round(yaw, 3), roll_degrees=0.0,
                         scale=[round(sx * 0.6, 3), round(sy * 0.6, 3), round(2.5 + 2 * unit(bid, 'crown_h'), 2)], rgb=rgb, roughness=0.7,
                         metallic=0.1, louvre=0.0, role='crown'))
    removed = 0
    fur = building.get('roof_furnishings')
    if fur:
        guard = box.buffer(1.0); kept = []
        for m in fur['modules']:
            if m['kind'] in ('RoofHVAC', 'RoofVent') and guard.contains(Point(m['position_m'][:2])):
                removed += 1; continue
            kept.append(m)
        fur['modules'] = kept
    return mods, removed


# ------------------------------------------------------------------------------------------------- window styles
# Office stock rarely has the small residential-size punched windows the v1 generator infers: widen upper-floor windows
# into ribbon glazing (narrow piers, spandrel band per floor) or large punched windows. Ground floors are left alone.
WINDOW_STYLES = {
    'office_tower': {'ribbon': 0.6, 'large_punched': 0.35, 'keep': 0.05},
    'midrise_commercial': {'ribbon': 0.3, 'large_punched': 0.5, 'keep': 0.2},
    'civic': {'large_punched': 0.4, 'keep': 0.6},
    'residential_tower': {'large_punched': 0.45, 'keep': 0.55},
    'midrise_residential': {'large_punched': 0.3, 'keep': 0.7},
}


def widen_windows(building, typology):
    """Returns (style, widened count). Idempotent: openings already widened carry 'widened'."""
    f = building['facade_detail']; bid = building['id']
    style = pick(bid, 'window_style', WINDOW_STYLES[typology]) if typology in WINDOW_STYLES else 'keep'
    if style == 'keep' or f.get('system') == 'curtain_wall':
        return 'keep', 0
    if any(o.get('widened') for e in f['edges'] for o in e['openings']):
        return style, sum(1 for e in f['edges'] for o in e['openings'] if o.get('widened'))
    fh = float(f.get('floor_height_m') or 3.5)
    if fh < 2.7:
        return 'keep', 0
    pier = 0.28 if style == 'ribbon' else 0.85 + 0.3 * unit(bid, 'pier')
    sill = (0.85 if style == 'ribbon' else 0.7) + 0.15 * unit(bid, 'sill')
    head = 0.32
    count = 0
    for e in f['edges']:
        L = e['length_m']; top = min(e['top_a_m'], e['top_b_m'])
        floors = {}
        for o in e['openings']:
            if o['kind'] == 'window' and o['z0'] >= 0.9 * fh and not o.get('storefront'):
                floors.setdefault(int(o['z0'] // fh), []).append(o)
        for k, row in floors.items():
            row.sort(key=lambda o: o['x0'])
            others = [o for o in e['openings'] if o not in row and int(o['z0'] // fh) == k]
            if others:
                continue
            base = k * fh; z0 = base + sill; z1 = min(base + fh - head, top - 0.25)
            if z1 - z0 < 1.0:
                continue
            new = []
            for j, o in enumerate(row):
                left = 0.3 if j == 0 else (row[j - 1]['x1'] + o['x0']) / 2 + pier / 2
                right = L - 0.3 if j == len(row) - 1 else (o['x1'] + row[j + 1]['x0']) / 2 - pier / 2
                if style == 'large_punched':  # keep the bay rhythm: at most 3.2 m wide, centred on the original window
                    c = (o['x0'] + o['x1']) / 2; half = min(1.6, (right - left) / 2)
                    left, right = max(left, c - half), min(right, c + half)
                if right - left < o['x1'] - o['x0']:
                    new.append((o['x0'], o['x1'])); continue
                new.append((left, right))
            for o, (x0, x1) in zip(row, new):
                o['x0'], o['x1'], o['z0'], o['z1'] = round(x0, 4), round(x1, 4), round(z0, 4), round(z1, 4); o['widened'] = True
                r = o.get('room')
                if r:
                    r['x0'] = round(max(0.0, min(r['x0'], o['x0'])), 4); r['x1'] = round(min(L, max(r['x1'], o['x1'])), 4)
                    r['z0'] = round(max(0.0, min(r['z0'], o['z0'])), 4); r['z1'] = round(min(top, max(r['z1'], o['z1'])), 4)
                count += 1
    return style, count
