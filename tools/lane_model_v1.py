"""MIT. OSM lane model and regional road-marking conventions.

Pure functions shared by lane-network, marking and traffic preparation:
  * conventions(lat, lon)  -> driving side, centre/edge line colours, dash pattern (Natural Earth country via
                              tools/country_lookup_v1.py; coarse country boxes as fallback)
  * lane_layout(road, conv) -> lane counts per direction, turn lanes, lane width, parking/cycle strips,
                               and the realistic carriageway width implied by the tags.
Stored road polylines follow OSM way order except oneway=-1, which prepare_scene already reversed
("stored forward" is always a legal travel direction for one-way roads).
References (definitions only, no copied data): https://wiki.openstreetmap.org/wiki/Key:lanes ,
https://wiki.openstreetmap.org/wiki/Key:turn , https://wiki.openstreetmap.org/wiki/Key:parking:lane ,
MUTCD part 3 (US marking colours/dimensions), Vienna Convention on Road Signs and Signals (white markings).
"""
import math
import re

# ---------------------------------------------------------------------------------------------
# Regional conventions. Boxes are deliberately coarse (lat_min, lat_max, lon_min, lon_max); the
# first match wins, so small exceptions precede the large regions that contain them. Callers may
# override every field explicitly (prepare_lanes_v1.py --driving-side/--centre-colour).
# ---------------------------------------------------------------------------------------------
_REGIONS = [
    # code, lat0, lat1, lon0, lon1, driving side, centre colour, edge colour
    ('HK', 22.15, 22.57, 113.82, 114.45, 'left', 'yellow', 'white'),   # double white/yellow mixed; yellow no-stopping edges
    ('MO', 22.10, 22.22, 113.52, 113.62, 'left', 'white', 'white'),
    ('MM', 9.5, 28.6, 92.2, 101.2, 'right', 'white', 'white'),
    ('LA', 13.9, 22.5, 100.0, 107.7, 'right', 'white', 'white'),
    ('KH', 10.4, 14.7, 102.3, 107.7, 'right', 'white', 'white'),
    ('VN', 8.4, 23.4, 102.1, 109.5, 'right', 'white', 'white'),
    ('PH', 4.5, 21.2, 116.9, 127.0, 'right', 'white', 'white'),
    ('TH', 5.6, 20.5, 97.3, 105.7, 'left', 'yellow', 'white'),
    ('SG', 1.15, 1.48, 103.6, 104.1, 'left', 'white', 'white'),
    ('MY', 0.8, 7.4, 99.6, 119.3, 'left', 'white', 'white'),
    ('BN', 4.0, 5.1, 114.0, 115.4, 'left', 'white', 'white'),
    ('TL', -9.5, -8.1, 124.0, 127.4, 'left', 'white', 'white'),
    ('PG', -11.7, -0.8, 140.8, 156.0, 'left', 'white', 'white'),
    ('ID', -11.0, 6.1, 95.0, 141.0, 'left', 'white', 'white'),
    ('JP', 24.0, 45.6, 122.9, 146.0, 'left', 'white', 'white'),
    ('KR', 33.0, 38.7, 124.5, 131.0, 'right', 'yellow', 'white'),
    ('LK', 5.9, 9.9, 79.5, 82.0, 'left', 'white', 'white'),
    ('NP', 26.3, 30.5, 80.0, 88.3, 'left', 'white', 'white'),
    ('BT', 26.7, 28.4, 88.7, 92.2, 'left', 'white', 'white'),
    ('BD', 20.5, 26.7, 88.0, 92.7, 'left', 'white', 'white'),
    ('IN', 6.5, 35.7, 68.0, 97.5, 'left', 'white', 'white'),
    ('PK', 23.6, 37.1, 60.8, 77.9, 'left', 'white', 'white'),
    ('MV', -0.8, 7.2, 72.5, 73.8, 'left', 'white', 'white'),
    ('AU', -44.0, -9.0, 112.0, 154.5, 'left', 'white', 'white'),
    ('NZ', -47.5, -34.0, 166.0, 179.0, 'left', 'white', 'white'),
    ('FJ', -21.0, -12.0, 176.0, 180.0, 'left', 'white', 'white'),
    ('CY', 34.5, 35.8, 32.2, 34.7, 'left', 'white', 'white'),
    ('MT', 35.7, 36.1, 14.1, 14.6, 'left', 'white', 'white'),
    ('IE', 51.3, 55.5, -10.7, -5.9, 'left', 'white', 'yellow'),
    ('GB', 49.8, 61.0, -8.7, 1.9, 'left', 'white', 'white'),
    # Southern/eastern Africa: left-hand traffic, white centre, yellow edge lines (SADC/EAC practice).
    ('SC', -10.5, -3.5, 46.0, 56.5, 'left', 'white', 'yellow'),
    ('MU', -20.6, -19.9, 57.2, 57.9, 'left', 'white', 'yellow'),
    ('ZA', -35.0, -22.0, 16.4, 33.0, 'left', 'white', 'yellow'),
    ('NA', -29.0, -16.9, 11.7, 25.3, 'left', 'white', 'yellow'),
    ('BW', -27.0, -17.7, 19.9, 29.4, 'left', 'white', 'yellow'),
    ('ZW', -22.5, -15.6, 25.2, 33.1, 'left', 'white', 'yellow'),
    ('MZ', -26.9, -10.4, 30.2, 41.0, 'left', 'white', 'yellow'),
    ('ZM', -18.1, -8.2, 21.9, 33.7, 'left', 'white', 'yellow'),
    ('MW', -17.2, -9.3, 32.6, 35.9, 'left', 'white', 'yellow'),
    ('UG', -1.5, 4.3, 29.5, 35.0, 'left', 'white', 'yellow'),
    ('KE', -4.8, 5.1, 33.9, 41.95, 'left', 'white', 'yellow'),
    ('TZ', -11.8, -1.0, 29.3, 40.5, 'left', 'white', 'yellow'),
    # Caribbean left-hand islands (coarse) before the Americas.
    ('JM', 17.6, 18.6, -78.5, -76.1, 'left', 'white', 'white'),
    ('BS', 20.8, 27.4, -79.6, -72.6, 'left', 'yellow', 'white'),
    ('TT', 10.0, 11.4, -61.95, -60.4, 'left', 'white', 'white'),
    ('BB', 13.0, 13.4, -59.7, -59.4, 'left', 'white', 'white'),
    ('GY', 1.1, 8.6, -61.4, -56.4, 'left', 'white', 'white'),
    ('SR', 1.8, 6.1, -58.1, -53.9, 'left', 'white', 'white'),
    # Yellow centre-line regions (right-hand traffic).
    ('US_CA', 14.5, 84.0, -170.0, -52.0, 'right', 'yellow', 'white'),   # USA, Canada, Mexico (yellow centre)
    ('BR', -34.0, 5.5, -74.0, -34.5, 'right', 'yellow', 'white'),
    ('CO_PE', -18.5, 13.0, -82.0, -66.8, 'right', 'yellow', 'white'),
    ('NO', 57.8, 71.5, 4.4, 31.5, 'right', 'yellow', 'white'),          # Norway/Finland/Svalbard (yellow centre)
    ('IS', 63.2, 66.6, -24.6, -13.4, 'right', 'yellow', 'white'),
]


# ---------------------------------------------------------------------------------------------
# Per-country conventions keyed by ISO 3166-1 alpha-2 (country from tools/country_lookup_v1.py, Natural Earth
# admin-0 polygons). Documented public knowledge, not surveyed markings: Vienna Convention white markings are
# the default; yellow centre lines separate opposing traffic in most of the Americas (MUTCD and Latin-American
# manuals), Norway/Finland/Iceland, South Korea, China, Taiwan and Thailand. Edge lines are yellow in southern/
# eastern Africa (SADC/EAC practice), Ireland (hard shoulders) and Israel. 'median_edge_colour' is the left
# (median-side) edge of divided roads: yellow in US/CA/MX-style manuals, Norway and the Gulf states (white
# lanes, yellow median edge in practice); it is informational and not consumed yet.
# Ambiguous cases, documented choice: AR/UY mix white broken and yellow no-passing centre lines -> yellow;
# CL and VE use white centre lines (yellow only in Chile's snowy south) -> white; JP/PH/ID/IN use yellow only
# for no-passing sections -> white; HK uses white centre lines with yellow no-stopping kerb lines -> white;
# VN -> white.
# ---------------------------------------------------------------------------------------------
_LEFT_HAND = set(
    'GB IE IM JE GG MT CY JP AU NZ IN PK BD LK NP BT MV TH MY SG BN ID TL PG FJ SB TO WS KI TV NR CK NU '
    'ZA NA BW ZW ZM MW MZ LS SZ KE TZ UG MU SC SH FK '
    'JM BS BB TT GY SR AG DM GD KN LC VC AI BM KY VG VI MS TC HK MO'.split())
_YELLOW_CENTRE = set(
    'US CA MX GT BZ SV HN NI CR PA CU DO HT PR CO EC PE BO PY BR AR UY BS '
    'NO FI IS SJ KR CN TW TH'.split())
_YELLOW_EDGE = set('ZA NA BW ZW ZM MW MZ LS SZ KE TZ UG SC MU IE IL'.split())
_YELLOW_MEDIAN_EDGE = set('US CA MX NO OM AE SA QA KW BH'.split())
_US_CA = ('US', 'CA', 'MX')


def _country_lookup():
    try:
        import country_lookup_v1
    except ImportError:
        import importlib.util
        import os
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'country_lookup_v1.py')
        spec = importlib.util.spec_from_file_location('country_lookup_v1', path)
        country_lookup_v1 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(country_lookup_v1)
    return country_lookup_v1


def _country_convention(latitude, longitude):
    """(code, side, centre, edge, median_edge) from the Natural Earth country, or None if unavailable."""
    try:
        iso = _country_lookup().country_code(latitude, longitude)
    except Exception:   # module, shapely or data missing -> coarse boxes
        return None
    if not iso:
        return None
    code = 'US_CA' if iso in _US_CA else iso
    edge = 'yellow' if iso in _YELLOW_EDGE else 'white'
    return (code, 'left' if iso in _LEFT_HAND else 'right', 'yellow' if iso in _YELLOW_CENTRE else 'white',
            edge, 'yellow' if iso in _YELLOW_MEDIAN_EDGE else edge)


def conventions(latitude, longitude, overrides=None):
    """Regional road-marking convention for a scene origin (documented prior, not legal advice).

    Country from Natural Earth admin-0 polygons (country_source 'natural_earth_admin0_v1'); the coarse boxes
    above are the fallback when the lookup is unavailable or the point is open ocean ('coarse_box_fallback').
    """
    found = _country_convention(latitude, longitude)
    if found:
        code, side, centre, edge, median_edge = found
        country_source = 'natural_earth_admin0_v1'
    else:
        country_source = 'coarse_box_fallback'
        code, side, centre, edge = 'default', 'right', 'white', 'white'
        for name, a, b, c, d, s, cc, ec in _REGIONS:
            if a <= latitude <= b and c <= longitude <= d:
                code, side, centre, edge = name, s, cc, ec
                break
        # Sweden/Denmark/Germany etc. fall into 'default' (white). Svalbard (NO box) and Finland share yellow.
        if code == 'NO' and longitude > 21 and latitude < 60.3:
            code, centre = 'EE_LV', 'white'      # Baltics south of the Gulf of Finland
        median_edge = 'yellow' if code in ('US_CA', 'NO') else edge
    us_style = centre == 'yellow' and code in ('US_CA',)
    result = {
        'region_code': code,
        'driving_side': side,
        'centre_colour': centre,
        'edge_colour': edge,
        # MUTCD: 10 ft dash / 30 ft gap; Vienna/EU urban lane lines are commonly 3 m / 6-9 m.
        'lane_dash_m': (3.05, 9.15) if us_style else (3.0, 9.0),
        'centre_dash_m': (3.05, 9.15) if us_style else (4.0, 8.0),
        'line_width_m': .15 if us_style else .12,
        'stop_line_width_m': .45 if us_style else .40,
        'crosswalk_style': 'continental' if us_style else 'zebra',
        'all_way_stop_prior': us_style,           # equal-class unsignalised crossings in US/CA use all-way stops
        'minor_control_prior': 'stop' if us_style else 'yield',
        'right_on_red': False,                    # conservative: vehicles never turn on red
        'median_edge_colour': median_edge,        # informational; no consumer yet
        'country_source': country_source,
        'source': ('Natural Earth admin-0 country + per-country table in tools/lane_model_v1.py'
                   if found else 'Coarse country boxes in tools/lane_model_v1.py') +
                  '; documented prior, not surveyed markings',
    }
    for key, value in (overrides or {}).items():
        if value is not None:
            result[key] = value
    return result


# ---------------------------------------------------------------------------------------------
# Lane layout from OSM tags.
# ---------------------------------------------------------------------------------------------
CLASS_RANK = {'motorway': 9, 'trunk': 8, 'primary': 7, 'secondary': 6, 'tertiary': 5, 'unclassified': 4,
              'residential': 3, 'living_street': 2, 'service': 1,
              'motorway_link': 8, 'trunk_link': 7, 'primary_link': 6, 'secondary_link': 5, 'tertiary_link': 4}
LANE_WIDTH = {'motorway': 3.65, 'trunk': 3.5, 'primary': 3.35, 'secondary': 3.25, 'tertiary': 3.15,
              'unclassified': 3.0, 'residential': 3.0, 'living_street': 2.75, 'service': 2.75}
TRAFFIC_CLASSES = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street',
                   'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link'}
_NO = {'no', 'private', 'agricultural', 'forestry', 'delivery', 'emergency'}


def _int(value, default=None):
    try:
        match = re.fullmatch(r'\s*(\d+)\s*', str(value))
        return int(match[1]) if match else default
    except TypeError:
        return default


def _metres(value):
    match = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*(m|ft|\')?\s*', str(value or ''))
    if not match:
        return None
    number = float(match[1])
    return number * .3048 if match[2] in ('ft', "'") else number


def traffic_eligible(road):
    """Roads that carry simulated general traffic (no service aisles, closed/private roads, bridges or tunnels)."""
    tags = road.get('tags', {})
    if tags.get('highway') not in TRAFFIC_CLASSES or tags.get('area') == 'yes':
        return False
    if tags.get('access') in _NO or tags.get('motor_vehicle') in _NO or tags.get('motorcar') in _NO or tags.get('vehicle') in _NO:
        return False
    if tags.get('tunnel', 'no') != 'no':
        return False  # no tunnel interiors drawn
    if tags.get('bridge', 'no') != 'no' or str(tags.get('layer', '0')) not in ('0', ''):
        # bridges / layered roads only with a deck model (infrastructure v1 draws decks, lifts lane paths onto them):
        # tools/prepare_lanes_v1.py --keep-elevated sets TT_LANES_BRIDGES=1; default at-grade network only
        import os
        if os.environ.get('TT_LANES_BRIDGES') != '1' or tags.get('bridge', 'no') == 'no':
            return False
    return True


def _turns(value):
    """'left|through;right|' -> [['left'], ['through','right'], []]"""
    if value is None:
        return None
    result = []
    for lane in str(value).split('|'):
        items = [t.strip() for t in lane.split(';') if t.strip() and t.strip() != 'none']
        norm = []
        for t in items:
            if t in ('left', 'slight_left', 'sharp_left'):
                norm.append('left')
            elif t in ('right', 'slight_right', 'sharp_right'):
                norm.append('right')
            elif t == 'through':
                norm.append('through')
            elif t in ('merge_to_left', 'merge_to_right', 'reverse'):
                norm.append(t)
        result.append(sorted(set(norm), key=norm.index))
    return result


def _strip(tags, side):
    """Width of a parking or cycle strip at a stored side ('left'/'right'), metres."""
    width = 0.
    parking = tags.get(f'parking:{side}') or tags.get('parking:both') or tags.get(f'parking:lane:{side}') or tags.get('parking:lane:both')
    orientation = tags.get(f'parking:{side}:orientation') or tags.get('parking:both:orientation') or parking
    if parking in ('lane', 'parallel', 'diagonal', 'perpendicular', 'marked', 'yes'):
        width += {'diagonal': 4.5, 'perpendicular': 5.0}.get(orientation, 2.3)
    cycle = tags.get(f'cycleway:{side}') or tags.get('cycleway:both') or tags.get('cycleway')
    if cycle in ('lane', 'exclusive', 'advisory', 'shared_busway'):
        width += 1.6 if cycle != 'shared_busway' else 0.
        if tags.get(f'cycleway:{side}:buffer') not in (None, 'no'):
            width += .6
    return width


# Paved shoulders of motorways / trunk roads (infrastructure realism v1). Priors after AASHTO Green Book / EN practice:
# outside (hard) shoulder 3.0 m motorway, 2.5 m trunk, 1.8 m links; inside (median) shoulder 1.2 m (2.4 m with >= 3
# lanes per direction) on one-way carriageways; OSM `shoulder` / `shoulder:<side>` / `shoulder:width` override.
# TT_LANES_SHOULDERS=0 restores the previous (no shoulder) layout.
SHOULDER_OUTER = {'motorway': 3.0, 'trunk': 2.5, 'motorway_link': 1.8, 'trunk_link': 1.8}


def shoulders(tags, kind, oneway, lanes_dir, conv, reversed_way=False):
    """(stored-left, stored-right) paved shoulder widths in metres."""
    import os
    if os.environ.get('TT_LANES_SHOULDERS', '1') == '0':
        return 0., 0.
    v = tags.get('shoulder')
    outer = SHOULDER_OUTER.get(kind)
    if outer is None and v in (None, 'no', 'none'):
        return 0., 0.
    if outer is None:
        outer = 1.8
    w = _metres(tags.get('shoulder:width'))
    if w is not None:
        outer = min(max(w, 0.), 5.)
    inner = (2.4 if (lanes_dir or 0) >= 3 else 1.2) if kind in ('motorway', 'trunk') else .6
    left_drive = conv.get('driving_side') == 'left'
    if oneway:
        left, right = (outer, inner) if left_drive else (inner, outer)
    else:
        left, right = outer, outer
    # explicit OSM sides (shoulder=left/right/both/yes/no, shoulder:left/right=yes/no), OSM side = stored side unless reversed
    sides = {'left': None, 'right': None}
    if v in ('no', 'none'):
        sides = {'left': False, 'right': False}
    elif v == 'both':
        sides = {'left': True, 'right': True}
    elif v in ('left', 'right'):
        sides = {'left': v == 'left', 'right': v == 'right'}
    for side in ('left', 'right'):
        sv = tags.get('shoulder:' + side)
        if sv in ('yes', 'no'):
            sides[side] = sv == 'yes'
    if reversed_way:
        sides = {'left': sides['right'], 'right': sides['left']}
    if sides['left'] is not None:
        left = (left or outer) if sides['left'] else 0.
    if sides['right'] is not None:
        right = (right or outer) if sides['right'] else 0.
    return float(left), float(right)


def lane_layout(road, conv):
    """Lane counts, turn lanes and widths in *stored* road order.

    forward  = lanes travelling along the stored polyline; backward = against it (two-way roads only).
    'centre' = a two-way centre turn lane (lanes:both_ways), rendered but not used by simulated traffic.
    Lane lists are ordered left->right in each lane's own travel direction.
    """
    tags = road.get('tags', {})
    kind = tags.get('highway', 'unclassified')
    reversed_way = tags.get('oneway') == '-1'
    oneway = bool(road.get('oneway')) or tags.get('junction') == 'roundabout' or kind in ('motorway', 'motorway_link')
    total = _int(tags.get('lanes'))
    fwd = _int(tags.get('lanes:backward' if reversed_way else 'lanes:forward'))
    bwd = _int(tags.get('lanes:forward' if reversed_way else 'lanes:backward'))
    centre = _int(tags.get('lanes:both_ways'), 0) if not oneway else 0
    explicit = total is not None or fwd is not None
    if oneway:
        fwd = fwd or total or (2 if kind in ('motorway', 'trunk') else 1)
        bwd = 0
    else:
        if total is None:
            total = (fwd or 1) + (bwd or 1) + centre
        if fwd is None and bwd is None:
            rest = total - centre
            if rest >= 3 and rest % 2 == 1 and conv.get('centre_colour') == 'yellow' and 'lanes:both_ways' not in tags:
                centre, rest = 1, rest - 1      # US-style odd lane count: a two-way left-turn lane
            fwd = max(1, (rest + 1) // 2) if rest % 2 else max(1, rest // 2)
            bwd = max(1, rest - fwd)
        elif fwd is None:
            fwd = max(1, total - bwd - centre)
        elif bwd is None:
            bwd = max(1, total - fwd - centre)
    if reversed_way:
        turn_f = _turns(tags.get('turn:lanes:backward') or (tags.get('turn:lanes') if oneway else None))
        turn_b = None
    else:
        turn_f = _turns(tags.get('turn:lanes:forward') or (tags.get('turn:lanes') if oneway else None))
        turn_b = _turns(tags.get('turn:lanes:backward'))
    if turn_f is not None and len(turn_f) != fwd:
        turn_f = None
    if turn_b is not None and len(turn_b) != bwd:
        turn_b = None
    lane_w = LANE_WIDTH.get(kind.replace('_link', ''), 3.0)
    # Stored left/right strips. For reversed OSM ways the stored left side is OSM's right side.
    left_strip = _strip(tags, 'right' if reversed_way else 'left')
    right_strip = _strip(tags, 'left' if reversed_way else 'right')
    sh_left, sh_right = shoulders(tags, kind, oneway, fwd, conv, reversed_way)
    left_strip += sh_left; right_strip += sh_right
    lanes_total = fwd + bwd + centre
    target = lanes_total * lane_w + left_strip + right_strip
    tagged_width = _metres(tags.get('width'))
    return {
        'forward': fwd, 'backward': bwd, 'centre': centre, 'oneway': oneway, 'explicit_lanes': explicit,
        'turn_forward': turn_f, 'turn_backward': turn_b,
        'nominal_lane_width_m': lane_w, 'left_strip_m': left_strip, 'right_strip_m': right_strip,
        'target_width_m': round(target, 3), 'tagged_width_m': tagged_width, 'class': kind,
        'rank': CLASS_RANK.get(kind, 3),
    }


def lane_offsets(layout, width, conv):
    """Lateral centre offsets (metres, + = right of the stored direction) and widths of each lane.

    Returns dict(forward=[(offset, width)...] left->right in travel direction, backward=[...] likewise,
    centre=[(offset,width)], carriageway=(left_edge, right_edge) offsets, separators=[...]).
    """
    n = layout['forward'] + layout['backward'] + layout['centre']
    usable = max(n * 2.5, width - layout['left_strip_m'] - layout['right_strip_m'])
    w = usable / n
    # Keep lanes realistic: excess width goes to the outer strips (shoulder/parking), not 5 m lanes.
    w = min(w, max(layout['nominal_lane_width_m'] + .35, 3.0))
    spare = width - n * w - layout['left_strip_m'] - layout['right_strip_m']
    left_edge = -width / 2 + layout['left_strip_m'] + spare / 2
    right_edge = left_edge + n * w
    left_side = conv['driving_side'] == 'left'
    # Lateral slots from the stored-left edge: slot k centre = left_edge + (k+.5)w
    slots = [left_edge + (k + .5) * w for k in range(n)]
    nb, nc, nf = layout['backward'], layout['centre'], layout['forward']
    if layout['oneway']:
        fwd_slots, bwd_slots, centre_slots = slots, [], []
    elif not left_side:   # right-hand traffic: backward lanes on the stored left
        bwd_slots, centre_slots, fwd_slots = slots[:nb], slots[nb:nb + nc], slots[nb + nc:]
    else:                 # left-hand traffic: forward lanes on the stored left
        fwd_slots, centre_slots, bwd_slots = slots[:nf], slots[nf:nf + nc], slots[nf + nc:]
    # Forward lanes left->right in travel direction == increasing stored offset.
    forward = [(o, w) for o in fwd_slots]
    # Backward lanes travel against the stored direction: their left is the stored right.
    backward = [(o, w) for o in reversed(bwd_slots)]
    return {'forward': forward, 'backward': backward, 'centre': [(o, w) for o in centre_slots],
            'carriageway': (left_edge, right_edge), 'lane_width_m': w}


def default_turns(lane_count, movements, side):
    """Allowed movement kinds per lane (left->right) when turn:lanes is absent."""
    near, far = ('right', 'left') if side == 'right' else ('left', 'right')   # near = kerb-side turn
    lanes = [set() for _ in range(lane_count)]
    has = set(movements)
    for i in range(lane_count):
        if 'through' in has:
            lanes[i].add('through')
    if lane_count == 1:
        lanes[0] |= has
        return lanes
    kerb, crossing = (lane_count - 1, 0) if side == 'right' else (0, lane_count - 1)
    if near in has:
        lanes[kerb].add(near)
    if far in has:
        lanes[crossing].add(far)
    if 'through' not in has:       # T-junction stem: split lanes between the turns
        for i in range(lane_count):
            if not lanes[i]:
                lanes[i].add(near if (i >= lane_count / 2) == (side == 'right') else far)
    return lanes


def turn_angle(d0, d1):
    """Signed angle (radians) from heading d0 to d1; + = counter-clockwise (left turn)."""
    return math.atan2(d0[0] * d1[1] - d0[1] * d1[0], d0[0] * d1[0] + d0[1] * d1[1])


def movement_kind(angle):
    deg = math.degrees(angle)
    if abs(deg) <= 32:
        return 'through'
    if abs(deg) >= 150:
        return 'uturn'
    return 'left' if deg > 0 else 'right'
