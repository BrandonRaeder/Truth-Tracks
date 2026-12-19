"""MIT. Regional road-vehicle mix for lane-level traffic (traffic v2).

Inputs are data, not places: the scene origin (latitude/longitude -> coarse world region), the lanes_v1 driving
side, and the hash-bound catalogue rows (data/assets/vehicles/ground_catalog_v2.json: body_type, market.regions,
market.steering, regional_mix_eligible, rig). Body-type shares per region are documented coarse priors from
published fleet compositions (e.g. US light-truck majority, European hatchback/estate majority, East-African
matatu minibuses, South-Asian auto-rickshaws); they are not counts for any particular street.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG_V2 = ROOT / 'data/assets/vehicles/ground_catalog_v2.json'

# (region, lat_min, lat_max, lon_min, lon_max) - first match wins
REGIONS = [
    ('latin_america', 14., 33., -118., -86.),      # Mexico / Central America before the North America box
    ('north_america', 14., 75., -170., -50.),
    ('latin_america', -57., 14., -120., -30.),
    ('europe', 35., 72., -25., 30.),
    ('europe', 41., 72., 30., 45.),
    ('middle_east', 12., 42., 25., 63.),
    ('east_africa', -12., 18., 28., 52.),
    ('southern_africa', -36., -12., 10., 41.),
    ('africa', -36., 38., -20., 52.),
    ('south_asia', 5., 37., 60., 92.),
    ('southeast_asia', -11., 24., 92., 142.),
    ('east_asia', 18., 55., 100., 146.),
    ('oceania', -50., -10., 110., 180.),
]
# market tags accepted for a region (models tagged for a neighbouring market are plausible imports)
ACCEPT = {'africa': ('east_africa', 'southern_africa', 'africa'), 'southeast_asia': ('southeast_asia', 'east_asia', 'south_asia')}
# body-type shares (sum ~1) per region; 'default' for anything unmatched
SHARES = {
    'north_america': {'sedan': .22, 'hatchback': .05, 'suv': .33, 'pickup': .19, 'taxi': .03, 'van': .07, 'truck': .08, 'bus': .03},
    'latin_america': {'sedan': .25, 'hatchback': .22, 'suv': .14, 'pickup': .12, 'taxi': .05, 'van': .05, 'minibus': .06, 'truck': .08, 'bus': .03},
    'europe': {'hatchback': .32, 'sedan': .26, 'suv': .2, 'pickup': .01, 'taxi': .03, 'van': .1, 'minibus': .01, 'truck': .05, 'bus': .03},
    'middle_east': {'sedan': .3, 'hatchback': .1, 'suv': .26, 'pickup': .12, 'taxi': .05, 'van': .04, 'minibus': .03, 'truck': .07, 'bus': .03},
    'east_africa': {'sedan': .2, 'hatchback': .14, 'suv': .14, 'pickup': .08, 'taxi': .02, 'van': .04, 'minibus': .2, 'truck': .08, 'bus': .04, 'auto_rickshaw': .06},
    'southern_africa': {'sedan': .24, 'hatchback': .22, 'suv': .14, 'pickup': .14, 'van': .03, 'minibus': .13, 'truck': .07, 'bus': .03},
    'africa': {'sedan': .25, 'hatchback': .15, 'suv': .12, 'pickup': .1, 'van': .04, 'minibus': .18, 'truck': .08, 'bus': .04, 'auto_rickshaw': .04},
    'south_asia': {'hatchback': .3, 'sedan': .1, 'suv': .1, 'pickup': .02, 'van': .04, 'minibus': .06, 'truck': .08, 'bus': .05, 'auto_rickshaw': .25},
    'southeast_asia': {'hatchback': .22, 'sedan': .25, 'suv': .2, 'pickup': .13, 'van': .05, 'minibus': .05, 'truck': .06, 'bus': .03, 'auto_rickshaw': .01},
    'east_asia': {'hatchback': .22, 'sedan': .32, 'suv': .25, 'van': .07, 'minibus': .02, 'truck': .07, 'bus': .03, 'taxi': .02},
    'oceania': {'hatchback': .18, 'sedan': .2, 'suv': .3, 'pickup': .15, 'van': .06, 'truck': .07, 'bus': .03, 'minibus': .01},
    'default': {'hatchback': .26, 'sedan': .28, 'suv': .2, 'pickup': .05, 'taxi': .02, 'van': .08, 'minibus': .02, 'truck': .06, 'bus': .03},
}
SIM_CLASS = {'sedan': 'car', 'hatchback': 'car', 'suv': 'car', 'pickup': 'car', 'taxi': 'car', 'auto_rickshaw': 'car',
             'van': 'van', 'minibus': 'van', 'truck': 'truck', 'bus': 'bus'}
LEGACY_WEIGHT = .3     # combined-mesh rows without wheel/lamp rigs: kept for variety, rigged v2 rows preferred


SUBREGION = {'Northern America': 'north_america', 'Central America': 'latin_america', 'Caribbean': 'latin_america',
             'South America': 'latin_america', 'Northern Europe': 'europe', 'Western Europe': 'europe',
             'Southern Europe': 'europe', 'Eastern Europe': 'europe', 'Western Asia': 'middle_east',
             'Northern Africa': 'middle_east', 'Central Asia': 'middle_east', 'Eastern Africa': 'east_africa',
             'Southern Africa': 'southern_africa', 'Middle Africa': 'africa', 'Western Africa': 'africa',
             'Southern Asia': 'south_asia', 'South-Eastern Asia': 'southeast_asia', 'Eastern Asia': 'east_asia',
             'Australia and New Zealand': 'oceania', 'Melanesia': 'oceania', 'Micronesia': 'oceania', 'Polynesia': 'oceania'}


def region_of(lat, lon):
    """UN subregion of the Natural Earth country (tools/country_lookup_v1.py); coarse boxes as a fallback."""
    try:
        from country_lookup_v1 import country_info
        info = country_info(lat, lon)
        if info and SUBREGION.get(info.get('subregion')):
            return SUBREGION[info['subregion']]
    except (ImportError, OSError, ValueError):
        pass
    for name, a, b, c, d in REGIONS:
        if a <= lat <= b and c <= lon <= d:
            return name
    return 'default'


def load_catalog(path=CATALOG_V2):
    data = json.loads(path.read_text())
    return data, hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- traffic v3 (opt-in: mix(..., traffic_v3=True))
CATALOG_V3 = ROOT / 'data/assets/vehicles/ground_catalog_v3.json'
# Two-wheeler share of vehicles in urban traffic streams: coarse priors from published classified counts and
# registration shares (e.g. Hanoi/HCMC ~80 %, Jakarta ~70 %, Indian metros ~50 %, Nairobi boda-bodas ~10-15 %,
# southern Europe ~10 %, US/Canada ~1 %). Country (Natural Earth ISO A2) first, then region; not counts for any street.
TWO_WHEEL_COUNTRY = {'VN': .8, 'KH': .7, 'LA': .65, 'ID': .7, 'TH': .45, 'MY': .35, 'PH': .4, 'MM': .55, 'TW': .55, 'IN': .55,
                     'PK': .45, 'BD': .35, 'NP': .55, 'LK': .45, 'CN': .12, 'JP': .05, 'KR': .04, 'SG': .12, 'HK': .03, 'IT': .12,
                     'GR': .15, 'ES': .08, 'PT': .06, 'FR': .05, 'NL': .06, 'DE': .03, 'GB': .02, 'US': .01, 'CA': .01, 'MX': .1,
                     'BR': .15, 'CO': .25, 'NG': .15, 'KE': .12, 'UG': .25, 'TZ': .15, 'RW': .2, 'EG': .06, 'IR': .15, 'TR': .05,
                     'AU': .02, 'NZ': .02}
TWO_WHEEL_REGION = {'southeast_asia': .55, 'south_asia': .5, 'east_asia': .08, 'europe': .05, 'north_america': .01, 'latin_america': .12,
                    'east_africa': .12, 'africa': .12, 'southern_africa': .03, 'middle_east': .05, 'oceania': .02, 'default': .05}
# scooter (step-through/automatic) fraction of two-wheelers; the rest are street motorcycles
SCOOTER_FRACTION = {'southeast_asia': .7, 'south_asia': .35, 'east_asia': .7, 'europe': .55, 'north_america': .25, 'latin_america': .3,
                    'east_africa': .15, 'africa': .15, 'southern_africa': .3, 'middle_east': .3, 'oceania': .4, 'default': .4}
TWO_WHEEL_PCU = .3     # passenger-car units of a two-wheeler (HCM/IRC-style equivalence, ~0.25-0.5)
SIM_CLASS_V3 = dict(SIM_CLASS, scooter='motorcycle', motorcycle='motorcycle')

# ---------------------------------------------------------------- vehicles v4 (opt-in: mix(..., traffic_v3='v4'))
CATALOG_V4 = ROOT / 'data/assets/vehicles/ground_catalog_v4.json'
SIM_CLASS_V4 = dict(SIM_CLASS_V3, kei='car', police='car', ambulance='van', fire_truck='truck', garbage_truck='truck',
                    school_bus='bus', tow_truck='truck')
# Service / special body-type shares of vehicles in an urban stream (coarse fleet-composition priors: police, ambulance,
# refuse and fire vehicles are each well under 1 % of traffic; school buses only where yellow type-C buses are used)
# and the kei-car share of the Japanese-dominated east-Asian prior. Added on top of SHARES (then renormalised).
SERVICE_SHARES = {'police': .006, 'ambulance': .003, 'fire_truck': .0015, 'garbage_truck': .004, 'tow_truck': .002}
REGION_EXTRA = {'north_america': {'school_bus': .004}, 'east_asia': {'kei': .08}}


def two_wheeler_share(lat, lon, region):
    try:
        from country_lookup_v1 import country_code
        code = country_code(lat, lon)
    except (ImportError, OSError, ValueError):
        code = None
    if code in TWO_WHEEL_COUNTRY:
        return TWO_WHEEL_COUNTRY[code], code, 'country'
    return TWO_WHEEL_REGION.get(region, TWO_WHEEL_REGION['default']), code, 'region'


_RETIRED = []


def retired():
    """Model ids the vehicles v4 audit took out of the mix (untextured bodies, placeholder legacy rows): excluded whichever
    catalogue version a caller mixes from (placement and lane traffic still use v2 rows)."""
    if not _RETIRED:
        ids = {'Ground_ClassicCityBus', 'Ground_CommerWalkThru'}
        try:
            for k, row in json.loads(CATALOG_V4.read_text(encoding='utf-8'))['models'].items():
                if 'untextured' in (row.get('mix_exclusion_reason') or ''):
                    ids.add(k)
        except (OSError, ValueError, KeyError):
            pass
        _RETIRED.append(frozenset(ids))
    return _RETIRED[0]


def mix(lat, lon, driving_side, max_width, path=CATALOG_V2, excluded=(), traffic_v3=False):
    """{'models': {sim_class: [model dicts with 'weight' and 'body_type']}, 'shares': {sim_class: share}, ...}.
    traffic_v3: catalogue v3 (two-wheelers with riders), country/region two-wheeler share, and left-/right-hand-drive
    models mirrored into the local driving convention instead of being down-weighted as grey imports."""
    if traffic_v3 == 'v4' and path in (CATALOG_V2, CATALOG_V3):
        path = CATALOG_V4
    elif traffic_v3 and path == CATALOG_V2:
        path = CATALOG_V3
    data, sha = load_catalog(path)
    region = region_of(lat, lon)
    accept = set(ACCEPT.get(region, (region,))) | {'global'}
    shares = SHARES.get(region, SHARES['default'])
    sim_class = SIM_CLASS_V4 if traffic_v3 == 'v4' else SIM_CLASS_V3 if traffic_v3 else SIM_CLASS
    if traffic_v3 == 'v4':
        shares = dict(shares, **SERVICE_SHARES, **REGION_EXTRA.get(region, {}))
    tw = None
    if traffic_v3:
        share, country, basis = two_wheeler_share(lat, lon, region)
        sf = SCOOTER_FRACTION.get(region, SCOOTER_FRACTION['default'])
        shares = dict({b: s * (1 - share) for b, s in shares.items()}, scooter=share * sf, motorcycle=share * (1 - sf))
        tw = {'share': share, 'scooter_fraction': sf, 'country': country, 'basis': basis, 'pcu': TWO_WHEEL_PCU,
              'population_factor': 1. / ((1 - share) + share * TWO_WHEEL_PCU)}
    rhd_market = driving_side == 'left'
    by_body = {}
    for key in sorted(data['models']):
        row = data['models'][key]
        if not row.get('runtime_ready') or not row.get('traffic_eligible', True) or not row.get('regional_mix_eligible', False):
            continue
        if key in retired():  # vehicles v4 audit (untextured / placeholder models) applies to every catalogue version
            continue
        if any(x in key for x in excluded):
            continue
        body = row.get('body_type')
        if body not in sim_class or body not in shares:
            continue
        L, W, H = row['dimensions_m']
        if W > max_width:
            continue
        market = row.get('market', {})
        regions = set(market.get('regions', []))
        if not regions & accept:
            continue
        w = 1.0 if region in regions or regions & set(ACCEPT.get(region, ())) else .5     # 'global' only
        steering = market.get('steering', 'either')
        mirror = False
        if (steering == 'LHD' and rhd_market) or (steering == 'RHD' and not rhd_market):
            if traffic_v3 and row.get('rig') == 'vehicles_v2':
                mirror = True                     # v3: mirrored (steering-side) variant of the separated-wheel rig
            else:
                w *= .15                                               # grey imports exist but are uncommon
        if row.get('rig') != 'vehicles_v2':
            w *= LEGACY_WEIGHT
        if row.get('era') == 'dated':
            w *= .6
        by_body.setdefault(body, []).append({'id': key, 'class': sim_class[body], 'body_type': body, 'length': float(L),
                                             'width': float(W), 'height': float(H), 'weight': w,
                                             'vmax': 13.9 if body == 'auto_rickshaw' else None,
                                             **({'mirror': True} if mirror else {})})
    # renormalise shares over the body types that have at least one model
    avail = {b: s for b, s in shares.items() if b in by_body}
    total = sum(avail.values()) or 1.
    body_share = {b: s / total for b, s in avail.items()}
    out = {'region': region, 'driving_side': driving_side, 'body_share': body_share, 'by_body': by_body,
           'catalog': path.relative_to(ROOT).as_posix(), 'catalog_sha256': sha,
           'source': 'tools/vehicle_mix_v2.py: coarse region from scene origin, documented body-type share priors, catalogue market tags'}
    if tw is not None:
        avail_tw = sum(body_share.get(b, 0.) for b in ('scooter', 'motorcycle'))
        tw['available_share'] = avail_tw
        tw['population_factor'] = 1. / ((1 - avail_tw) + avail_tw * TWO_WHEEL_PCU)   # same road occupancy (PCU) prior
        out['two_wheelers'] = tw
        out['steering_policy'] = ('LHD/RHD-modelled separated-wheel rigs are mirrored into the local driving convention '
                                  '(steering on the kerb-far side); legacy combined meshes keep the grey-import weight')
    return out
