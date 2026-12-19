"""MIT. Deterministic per-vehicle appearance randomizer for traffic v2 (paint colour/finish, wear, rims, window tint).

appearance(vehicle_key, body_type, era, region, country, climate, seed) -> dict recorded in lane_traffic_v1.vehicles[]
and applied natively (TruthLaneTraffic.cpp / TruthGroundVehicles.cpp). The same inputs always give the same output
(sha256-seeded, no global RNG), so replays and labels agree.

Priors (documented approximations, not counts for any street):
  * Colour shares by world region follow the published annual automotive colour-popularity surveys (white/black/grey/
    silver dominant everywhere; white strongest in Asia, the Gulf and Africa, grey/black stronger in Europe, more
    silver/grey in South America) plus a long tail of saturated colours.
  * Finish: solid, metallic flake (common on grey/silver/blue), pearl (white/light colours), matte (rare), two-tone roofs.
  * Vehicle age: regional fleet mean age prior; older vehicles carry faded/oxidised paint, more so under strong UV
    (tropical/arid Koppen climates).
  * Dirt/dust: climate prior (arid dust, tropical mud, cold-winter road grime, temperate light), scaled by age and a
    per-vehicle draw; commercial vehicles dirtier.
  * Rims: alloy silver / dark / black alloy / steel; steel more likely on old and commercial vehicles.
  * Window tint (0 clear .. 1 very dark) stronger in hot/sunny markets.
  * Vans, trucks and minibuses: fleet whites (plain or with a single colour band) besides private colours.
  * Taxis: country livery prior (where a dominant livery is well known), else white/silver.
"""
import hashlib

REGION_COLOURS = {   # name: share (percent) per region; long tail added separately
    'north_america': {'white': 25, 'black': 22, 'grey': 21, 'silver': 10, 'blue': 9, 'red': 9, 'beige_brown': 2, 'green': 1},
    'latin_america': {'white': 37, 'grey': 20, 'silver': 18, 'black': 16, 'red': 4, 'blue': 3, 'beige_brown': 1},
    'europe': {'grey': 27, 'white': 23, 'black': 22, 'blue': 10, 'silver': 7, 'red': 7, 'green': 2, 'beige_brown': 1},
    'middle_east': {'white': 47, 'silver': 14, 'black': 13, 'grey': 12, 'beige_brown': 5, 'blue': 3, 'red': 3},
    'east_africa': {'white': 39, 'silver': 16, 'black': 15, 'grey': 12, 'blue': 6, 'red': 5, 'beige_brown': 3, 'green': 2},
    'southern_africa': {'white': 38, 'silver': 17, 'grey': 15, 'black': 13, 'blue': 6, 'red': 6, 'beige_brown': 2},
    'africa': {'white': 40, 'silver': 15, 'black': 15, 'grey': 12, 'blue': 6, 'red': 5, 'beige_brown': 3},
    'south_asia': {'white': 44, 'silver': 15, 'grey': 13, 'black': 9, 'red': 7, 'blue': 7, 'beige_brown': 3},
    'southeast_asia': {'white': 45, 'black': 15, 'grey': 13, 'silver': 10, 'red': 6, 'blue': 6, 'beige_brown': 3},
    'east_asia': {'white': 49, 'black': 15, 'grey': 12, 'silver': 8, 'blue': 6, 'red': 5, 'beige_brown': 2},
    'oceania': {'white': 33, 'grey': 19, 'black': 16, 'silver': 11, 'blue': 10, 'red': 8, 'green': 1},
    'default': {'white': 35, 'black': 19, 'grey': 19, 'silver': 8, 'blue': 8, 'red': 7, 'beige_brown': 2, 'green': 1},
}
LONG_TAIL = {'orange': .5, 'yellow': .6, 'bright_green': .3, 'teal': .3, 'purple': .2, 'bright_red': .4, 'lime': .1}   # percent
# linear RGB base colours (with per-vehicle shade jitter)
COLOUR_RGB = {'white': (.80, .81, .80), 'black': (.012, .013, .015), 'grey': (.16, .17, .18), 'silver': (.42, .44, .46),
              'blue': (.025, .07, .24), 'red': (.38, .02, .015), 'beige_brown': (.22, .14, .07), 'green': (.03, .11, .05),
              'orange': (.75, .2, .015), 'yellow': (.72, .5, .02), 'bright_green': (.08, .45, .05), 'teal': (.02, .25, .25),
              'purple': (.12, .03, .25), 'bright_red': (.65, .02, .02), 'lime': (.35, .65, .03)}
METALLIC_SHARE = {'white': .25, 'black': .45, 'grey': .7, 'silver': .9, 'blue': .65, 'red': .5, 'beige_brown': .6, 'green': .55}
MEAN_AGE = {'north_america': 12.5, 'europe': 12., 'east_asia': 8., 'middle_east': 7., 'east_africa': 16., 'southern_africa': 13.,
            'africa': 17., 'south_asia': 10., 'southeast_asia': 9., 'latin_america': 14., 'oceania': 11., 'default': 12.}
TINT = {'middle_east': .65, 'east_africa': .45, 'southern_africa': .45, 'africa': .45, 'south_asia': .4, 'southeast_asia': .55,
        'latin_america': .45, 'north_america': .3, 'oceania': .35, 'east_asia': .3, 'europe': .2, 'default': .3}
TAXI = {'US': ('yellow', None), 'CA': ('yellow', None), 'MX': ('white', 'red'), 'GB': ('black', None), 'IE': ('silver', None),
        'DE': ('ivory', None), 'AT': ('black', None), 'FR': ('black', None), 'IT': ('white', None), 'ES': ('white', 'red'),
        'IN': ('black', 'yellow'), 'KE': ('white', 'yellow'), 'ZA': ('white', None), 'HK': ('red', None), 'JP': ('white', None),
        'CN': ('yellow', None), 'TH': ('pink', None), 'AE': ('beige_brown', None), 'BR': ('white', None), 'AR': ('black', 'yellow'),
        'AU': ('white', None), 'SG': ('blue', None), 'VN': ('white', 'green')}
EXTRA_RGB = {'ivory': (.72, .66, .5), 'pink': (.7, .15, .3)}
FLEET_BAND = ['bright_red', 'blue', 'green', 'orange', 'yellow', 'teal']
DIRT_RGB = {'arid': (.32, .24, .16), 'tropical': (.22, .14, .08), 'cold': (.12, .11, .1), 'temperate': (.16, .14, .11)}


def _u(*key):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, key)).encode()).digest()[:8], 'little') / 2 ** 64


def _pick(weights, *key):
    r = _u(*key) * sum(weights.values())
    for k in sorted(weights):
        r -= weights[k]
        if r <= 0:
            return k
    return sorted(weights)[-1]


def climate_group(koppen):
    """Beck et al. (2018/2023) Koppen-Geiger class id -> coarse group."""
    if koppen is None:
        return 'temperate'
    if 1 <= koppen <= 3:
        return 'tropical'
    if 4 <= koppen <= 7:
        return 'arid'
    if 17 <= koppen <= 30:
        return 'cold'
    return 'temperate'


def _rgb(name, *key):
    base = COLOUR_RGB.get(name) or EXTRA_RGB.get(name) or COLOUR_RGB['white']
    j = 1 + (_u(*key, 'shade') - .5) * .16
    return [round(min(1., c * j), 4) for c in base]


def appearance(vkey, body_type, era, region, country, koppen, seed=7):
    key = (seed, vkey)
    climate = climate_group(koppen)
    shares = dict(REGION_COLOURS.get(region, REGION_COLOURS['default']))
    shares.update(LONG_TAIL)
    commercial = body_type in ('van', 'truck', 'minibus', 'bus')
    livery = 'private'
    band = None
    if body_type == 'taxi':
        name, band_name = TAXI.get(country, ('white', None))
        livery = 'taxi'; band = band_name
    elif commercial and _u(*key, 'fleet') < .65:
        name = 'white'; livery = 'fleet'
        if _u(*key, 'band') < .35:
            band = FLEET_BAND[int(_u(*key, 'bandc') * len(FLEET_BAND))]
    else:
        name = _pick(shares, *key, 'colour')
    # age: exponential-ish around the regional mean, vintage rows older
    mean = MEAN_AGE.get(region, 12.) * (1.6 if era in ('vintage', 'dated') else 1.)
    age = round(min(40., -mean * 0.8 * __import__('math').log(max(1e-6, 1 - _u(*key, 'age'))) + 0.5), 1)
    # finish
    f = _u(*key, 'finish')
    if name in ('white',) and f < .3 and livery == 'private':
        finish = 'pearl'
    elif f < METALLIC_SHARE.get(name, .3) * (0.3 if livery != 'private' else 1.):
        finish = 'metallic'
    elif livery == 'private' and _u(*key, 'matte') < .012:
        finish = 'matte'
    else:
        finish = 'solid'
    two_tone = livery == 'private' and body_type in ('hatchback', 'suv', 'sedan') and _u(*key, 'twotone') < .04
    uv = {'tropical': 1.2, 'arid': 1.4}.get(climate, 1.)
    fade = round(min(1., max(0., (age - 9) / 18.) * uv * (.5 + _u(*key, 'fade'))), 3) if finish != 'matte' else 0.
    dirt_base = {'arid': .35, 'tropical': .25, 'cold': .3, 'temperate': .12}[climate]
    dirt = round(min(1., dirt_base * (1.6 if commercial else 1.) * (.4 + 1.2 * _u(*key, 'dirt')) * (1 + age / 30.)), 3)
    rough = {'solid': .22, 'metallic': .18, 'pearl': .16, 'matte': .65}[finish] + min(.3, age * .012)
    metallic = {'solid': .0, 'metallic': .7, 'pearl': .35, 'matte': .0}[finish]
    rim_w = {'alloy_silver': 55, 'alloy_dark': 15, 'alloy_black': 12, 'steel': 18 * (2.5 if commercial or age > 15 else 1.)}
    rim = _pick(rim_w, *key, 'rim')
    rim_rgb = {'alloy_silver': (.55, .56, .57), 'alloy_dark': (.12, .12, .13), 'alloy_black': (.02, .02, .02), 'steel': (.06, .06, .06)}[rim]
    tint = round(min(.95, max(0., TINT.get(region, .3) + (_u(*key, 'tint') - .5) * .5)), 3)
    out = {'paint': name, 'paint_rgb': _rgb(name, *key), 'finish': finish, 'livery': livery,
           'metallic': round(metallic, 3), 'roughness': round(min(.85, rough), 3), 'age_years': age, 'fade': fade,
           'dirt': dirt, 'dirt_rgb': list(DIRT_RGB[climate]), 'climate': climate,
           'two_tone_rgb': [.015, .015, .017] if two_tone else None,
           'band_rgb': _rgb(band, *key, 'band') if band else None, 'band': band,
           'rim': rim, 'rim_rgb': list(rim_rgb), 'rim_metallic': .9 if rim.startswith('alloy') else .4,
           'window_tint': tint}
    return out


SOURCE = ('tools/vehicle_appearance_v2.py: sha256-seeded per vehicle; regional colour shares (colour-popularity surveys, '
          'approximate), finish/age/fade/dirt/rim/tint priors by region and Koppen climate')
