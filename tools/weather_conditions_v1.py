"""MIT. Weather + time-of-day scenarios for dataset variety (weather v1), deterministic and replayable.

    weather_conditions_v1.py <scene.json> <utc> [--weather auto|<scenario>] [--time-of-day keep|auto|day|golden|dawn|blue|night]
                              [--seed N]                          (prints the conditions and the run_dataset_export flags)

`auto` samples precipitation (type, intensity), ground state (dry / damp / wet / puddled / snow / slush), fog type
(radiation fog in low ground at dawn, advection / coastal haze, mineral dust haze in arid climates, precipitation
haze), clouds consistent with all of that, and optionally the time of day, from broad climatological priors over the
Koppen class at the scene origin, hemisphere season, latitude, elevation and local solar hour. It is a scenario
sampler for training-data variety, NOT a forecast or reanalysis. Nothing is location-specific: only climate class,
latitude, month, solar hour, elevation and whether the scene has open water enter. Same inputs -> same choice
(sha256-seeded). Named scenarios (rain, snowfall, fog, ...) force a state; climate is still used for details.

The chosen state is written to the run as labels (manifest weather_v1.conditions) and drives:
  clouds        sky preset / coverage / base (tools/sky_presets_v2.py presets; storm keeps the accepted V1 model),
  rain          the accepted storm rain ribbons (-TTStormEffects, rain amount, wind) + crowd umbrellas,
  surfaces      weather v1 decals (wet darkening/gloss, puddles + ripples, snow cover, slush + wheel tracks),
  snowfall      seeded lit snow sprites, vehicle spray behind moving vehicles on wet roads,
  fog           the physical fog layer (optical range at a reference altitude, scale height, albedo, dust tint),
  night         interior-light activity by local clock time (rooms, context windows, glazing),
  exposure      an EV100 prior (sun altitude, cloud, precipitation, snow, street lights) -> shutter / ISO / aperture.
"""
import argparse
import datetime
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
VERSION = 'truthtracks_weather_conditions_v1'
SCENARIOS = ('clear', 'overcast', 'drizzle', 'rain', 'heavy_rain', 'storm', 'after_rain', 'snow', 'snowfall', 'heavy_snow', 'slush',
             'fog', 'mist', 'haze', 'dust')
TIME_CLASSES = ('day', 'golden', 'dawn', 'blue', 'night', 'golden_evening', 'dusk', 'blue_evening')

# Koppen class -> (coldest-month mean C, warmest-month mean C, diurnal half range C): broad class-typical values.
CLIMATE_T = {'Af': (25, 28, 4), 'Am': (24, 28, 4.5), 'Aw': (21, 28, 6), 'As': (22, 28, 6), 'BWh': (14, 34, 8), 'BWk': (-1, 25, 8),
             'BSh': (14, 30, 7), 'BSk': (-3, 22, 7.5), 'Csa': (9, 25, 6), 'Csb': (8, 18, 5.5), 'Csc': (1, 12, 5), 'Cwa': (8, 26, 5.5),
             'Cwb': (10, 18, 6), 'Cwc': (2, 12, 6), 'Cfa': (4, 26, 5), 'Cfb': (3, 17, 4.5), 'Cfc': (-1, 11, 3.5), 'Dsa': (-4, 23, 7),
             'Dsb': (-5, 18, 7), 'Dsc': (-12, 13, 6), 'Dsd': (-30, 12, 6), 'Dwa': (-10, 25, 6), 'Dwb': (-14, 19, 6), 'Dwc': (-24, 15, 6),
             'Dwd': (-38, 14, 6), 'Dfa': (-6, 24, 6), 'Dfb': (-10, 18, 5.5), 'Dfc': (-20, 15, 5.5), 'Dfd': (-38, 14, 5), 'ET': (-15, 6, 3.5),
             'EF': (-30, -5, 3)}


def season(latitude, month):
    m = month if latitude >= 0 else (month + 5) % 12 + 1
    return 'summer' if m in (6, 7, 8) else 'winter' if m in (12, 1, 2) else 'spring' if m in (3, 4, 5) else 'autumn'


def solar_altitude(lat, lon, when):
    """NOAA approximate solar elevation (deg, ~0.2 deg) for an aware/naive-UTC datetime."""
    doy = when.timetuple().tm_yday; hour = when.hour + when.minute / 60 + when.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqt = 229.18 * (.000075 + .001868 * math.cos(g) - .032077 * math.sin(g) - .014615 * math.cos(2 * g) - .040849 * math.sin(2 * g))
    decl = (.006918 - .399912 * math.cos(g) + .070257 * math.sin(g) - .006758 * math.cos(2 * g) + .000907 * math.sin(2 * g)
            - .002697 * math.cos(3 * g) + .00148 * math.sin(3 * g))
    tst = hour * 60 + eqt + 4 * lon; ha = math.radians(tst / 4 - 180); la = math.radians(lat)
    cz = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    return math.degrees(math.asin(max(-1., min(1., cz))))


def air_temp(koppen, latitude, when, solar_hour):
    cold, warm, diurnal = CLIMATE_T.get(koppen or '', (5, 20, 5))
    doy = when.timetuple().tm_yday; peak = 200 if latitude >= 0 else 17
    seasonal = (cold + warm) / 2 + (warm - cold) / 2 * math.cos(2 * math.pi * (doy - peak) / 365.25)
    return seasonal + diurnal * math.cos(2 * math.pi * (solar_hour - 15) / 24), seasonal


def precip_probability(koppen, sea):
    k = koppen or ''
    if k == 'Af': return .22
    if k == 'Am': return .25 if sea in ('summer', 'autumn') else .07
    if k.startswith('A'): return .18 if sea in ('summer', 'autumn') else .025
    if k.startswith('BW'): return .012
    if k.startswith('BS'): return .05 if sea in ('summer', 'spring') else .035
    if k.startswith('Cs'): return .15 if sea == 'winter' else .08 if sea in ('spring', 'autumn') else .02
    if k.startswith('Cw'): return .22 if sea == 'summer' else .04
    if k.startswith('Cf'): return .17 if k == 'Cfb' or k == 'Cfc' else .13
    if k.startswith('Dw'): return .16 if sea == 'summer' else .03
    if k.startswith('Ds'): return .11 if sea == 'winter' else .04
    if k.startswith('D'): return .12
    if k.startswith('E'): return .14
    return .1


def _units(seed_material):
    digest = hashlib.sha256(json.dumps(seed_material, sort_keys=True).encode()).digest()
    return [int.from_bytes(digest[4 * i:4 * i + 4], 'little') / 2 ** 32 for i in range(8)], int.from_bytes(digest[28:32], 'little') - 2 ** 31


def pick(table, r):
    total = sum(table.values()); acc = 0.
    for key, value in sorted(table.items()):
        acc += value / total
        if r < acc:
            return key
    return sorted(table)[-1]


def scene_facts(scene):
    from sky_presets_v2 import scene_climate
    koppen, ground = scene_climate(scene)
    t = scene.get('terrain') or {}; heights = t.get('heights_m') or [0.]
    zmin, zmax = float(min(heights)), float(max(heights))
    ws = scene.get('water_surfaces') or {}; coast = scene.get('coast') or {}
    coastal = bool(ws.get('vertices')) or bool(coast.get('water_polygons')) or 'water_v2' in scene or 'satellite_bathymetry_v1' in scene
    fixtures = (scene.get('street_lighting') or {}).get('fixtures') or []; lit = len(fixtures)
    area = max((t.get('east_m', 500) - t.get('west_m', -500)) * (t.get('north_m', 500) - t.get('south_m', -500)), 1.)
    def ring_area(r):
        return abs(sum(r[i][0] * r[(i + 1) % len(r)][1] - r[(i + 1) % len(r)][0] * r[i][1] for i in range(len(r)))) / 2 if len(r) >= 3 else 0.
    built = sum(ring_area(b.get('footprint') or []) for b in scene.get('buildings') or []) / area
    return dict(koppen=koppen, ground_asl_m=ground, terrain_min_asl_m=round(ground + zmin, 1), terrain_relief_m=round(zmax - zmin, 1),
                coastal=coastal, street_lights=lit, buildings=len(scene.get('buildings') or []),
                lamp_lumens=float(sum(float(f.get('lumens') or 0) for f in fixtures)), area_m2=round(area, 1), built_fraction=round(min(built, 1.), 4))


def choose_time(lat, lon, base, cls, r1, r2):
    """UTC on the base date where the sun altitude falls in the class band (morning / evening by r1)."""
    bands = {'day': (25, 90), 'golden': (2.5, 9), 'dawn': (-3, 2.5), 'blue': (-8, -3.5), 'night': (-90, -14)}
    evening = {'golden_evening': 'golden', 'dusk': 'dawn', 'blue_evening': 'blue'}
    forced_evening = cls in evening; cls = evening.get(cls, cls)
    lo, hi = bands[cls]; day = datetime.datetime(base.year, base.month, base.day, tzinfo=datetime.timezone.utc)
    samples = [(m, solar_altitude(lat, lon, day + datetime.timedelta(minutes=m))) for m in range(-12 * 60, 36 * 60, 5)]
    local = lambda m: ((m / 60 + lon / 15) % 24)
    hits = [m for m, alt in samples if lo <= alt <= hi]
    if cls in ('golden', 'dawn', 'blue'):
        morning = False if forced_evening else r1 < (.65 if cls == 'dawn' else .4)
        hits = [m for m in hits if (local(m) < 12) == morning] or hits
    if cls == 'night':
        hits = [m for m in hits if local(m) >= 20 or local(m) < 5] or hits
    if not hits:  # polar day / night: nearest achievable altitude
        target = (lo + hi) / 2; m = min(samples, key=lambda s: abs(s[1] - target))[0]
        return day + datetime.timedelta(minutes=m), False
    run = hits[int(r2 * len(hits)) % len(hits)]
    return day + datetime.timedelta(minutes=run), True


def exposure_ev100(sun_alt, cloud, precip, intensity, snow_cover, fog, street_lights):
    if sun_alt >= 20: ev = 14.6
    elif sun_alt >= 6: ev = 14.6 - (20 - sun_alt) * .07
    elif sun_alt >= 0: ev = 13.6 - (6 - sun_alt) * .35
    elif sun_alt >= -6: ev = 11.5 + sun_alt * .9
    else: ev = 6.1 + (sun_alt + 6) * .5
    floor = 2.5 if street_lights else -1.5
    ev = max(ev, floor) if sun_alt < -6 else ev
    if sun_alt > -4:
        ev -= {'overcast': 1.3, 'stratus': 1.1, 'storm': 2.0, 'broken': .4}.get(cloud, 0.)
        if precip != 'none': ev -= .4 + .8 * intensity
        if snow_cover > .5: ev += .6
        if fog in ('radiation', 'mist'): ev += .3
    return round(ev, 2)


def camera_for(ev100, fps=30):
    """Preference order: base ISO and f/8 by day; open the aperture before raising ISO above 1600 (dusk / night)."""
    tmax = min(1 / 30, .8 / max(fps, 1))
    ladder = [(8., i) for i in (50, 100, 200, 400)] + [(5.6, i) for i in (400, 800)] + [(4., i) for i in (800, 1600)] +              [(2.8, i) for i in (1600, 3200, 6400, 12800, 25600)] + [(2., 25600)]
    for n, iso in ladder:
        t = n * n / (2 ** ev100 * iso / 100)
        if 1 / 8000 <= t <= tmax:
            return dict(exposure_s=round(t, 6), iso=iso, aperture=n, ev100=ev100)
    return dict(exposure_s=round(tmax, 6), iso=25600, aperture=2., ev100=ev100)


def interior_activity(local_hour):
    h = local_hour % 24
    if 17 <= h < 19: return .9
    if 19 <= h < 23: return 1.
    if h >= 23 or h < 1: return .65
    if 1 <= h < 5: return .3
    if 5 <= h < 7: return .55
    return .4


# ---------------------------------------------------------------------------------------------------------------------
# weather v2 extras (night lighting, white balance, lamp demand, snow depth): priors, recorded in the conditions file.
# Lit-window shares by building class and local clock hour: evening peak in homes, office / retail working hours, shops'
# display lighting after closing. Broad occupancy-shape priors, not observed occupancy.
INTERIOR_CLASSES = ('residential', 'office', 'retail', 'hotel', 'civic', 'industrial')


def interior_shares(h):
    h = h % 24
    def band(table):
        for lo, hi, v in table:
            if (lo <= h < hi) if lo < hi else (h >= lo or h < hi):
                return v
        return table[-1][2]
    upper = dict(residential=band([(5, 7, .25), (7, 16, .12), (16, 18, .3), (18, 23, .55), (23, 1, .3), (1, 5, .07)]),
                 office=band([(7, 18, .7), (18, 20, .35), (20, 23, .15), (23, 7, .07)]),
                 retail=band([(8, 20, .6), (20, 23, .2), (23, 8, .06)]),
                 hotel=band([(6, 9, .35), (9, 17, .2), (17, 23, .5), (23, 2, .3), (2, 6, .08)]),
                 civic=band([(7, 18, .55), (18, 21, .25), (21, 7, .04)]),
                 industrial=band([(6, 19, .4), (19, 6, .08)]))
    ground = dict(residential=round(upper['residential'] * .8, 3),
                  office=band([(7, 19, .8), (19, 23, .45), (23, 7, .3)]),      # lobbies / ground-floor shops stay lit late
                  retail=band([(8, 21, .9), (21, 24, .55), (0, 8, .35)]),       # display windows lit after closing
                  hotel=.85, civic=band([(7, 19, .6), (19, 23, .3), (23, 7, .15)]), industrial=upper['industrial'])
    cool = dict(residential=.1, office=.75, retail=.65, hotel=.3, civic=.6, industrial=.85)
    return dict(local_hour=round(h, 2), upper=upper, ground=ground, cool=cool,
                context=round(.65 * upper['residential'] + .35 * upper['office'], 3))


def white_balance_k(sun, cloud, lit):
    """Camera auto-white-balance prior: partial adaptation to the scene illuminant CCT (cameras keep some sunset warmth and
    blue-hour blue). Returns (white balance K, illuminant CCT K)."""
    overcast = cloud in ('overcast', 'stratus', 'storm'); day = 6500. if overcast else 5800.
    if sun >= 25: cct = day
    elif sun >= 5: cct = 6500. if overcast else 4300. + (sun - 5) / 20 * 1500.
    elif sun >= 0: cct = 6500. if overcast else 3400. + sun / 5 * 900.
    elif sun >= -6:
        warm = 6500. if overcast else 3400.; cct = warm + (9500. - warm) * min(-sun / 4., 1.)
    else: cct = 3600. if lit else 4100.
    a = .6 if sun < -6 else .55 if cct < 6500 else .35
    return round(6500. + a * (cct - 6500.)), round(cct)


def sky_glow_mcd(facts, labels):
    """Zenith artificial sky luminance prior from the settlement in the scene (street-lamp lumen density + built fraction),
    scaled to typical zenith brightness of settlement classes (inner city ~15 mcd/m2, small towns 1-3) and by cloud / fog /
    precipitation backscatter. Natural sky (~0.2 mcd/m2) included."""
    density = float(facts.get('lamp_lumens') or 0.) / max(float(facts.get('area_m2') or 1e6), 1e4)
    zen = .2 + 3.5 * min(density, 5.) + 15. * min(float(facts.get('built_fraction') or 0.), .6)
    amp = {'overcast': 3., 'stratus': 3., 'storm': 2.5, 'broken': 1.7, 'cumulus': 1.3, 'fair': 1.2}.get(labels.get('cloud'), 1.)
    if labels.get('fog') not in (None, 'none'): amp *= 1.5
    if labels.get('precipitation') not in (None, 'none'): amp *= 1.4
    return round(min(zen * amp, 80.), 3)


def snow_depth(s, labels, month_mean, r):
    cover = float(s.get('snow') or 0.)
    if cover <= 0: return 0.
    if labels.get('ground') == 'slush': return round(.02 + .03 * r, 3)
    d = .03 + .22 * max(0., cover - .3) / .7
    if (labels.get('koppen') or '')[:1] in ('D', 'E') and month_mean < -5: d *= 1.6
    if labels.get('precipitation') == 'snow': d += .05 * float(labels.get('precipitation_intensity') or 0.)
    return round(min(.6, d * (.8 + .4 * r)), 3)


def weather_v2_extras(facts, labels, s, local_clock, month_mean, seed_material):
    r, _ = _units(seed_material)
    lit = facts.get('street_lights', 0) > 0 or facts.get('buildings', 0) > 30
    sun = float(labels['sun_altitude_deg']); I = float(labels.get('precipitation_intensity') or 0.)
    demand = 0.   # dipped headlights by day: rain / snow, fog, dark overcast near dusk
    if labels.get('precipitation') != 'none': demand = max(demand, min(1., .5 + .6 * I))
    vis = labels.get('visibility_m')
    if vis: demand = max(demand, 1. if vis < 1000 else .6 if vis < 3000 else 0.)
    if labels.get('cloud') in ('overcast', 'storm', 'stratus') and sun < 12: demand = max(demand, .5)
    wb, cct = white_balance_k(sun, labels.get('cloud'), lit)
    return dict(version='truthtracks_weather_v2', white_balance_k=wb, scene_illuminant_cct_k=cct, sky_glow_mcd_m2=sky_glow_mcd(facts, labels),
                lamp_demand=round(demand, 3), snow_depth_m=snow_depth(s, labels, month_mean, r[0]), interior=interior_shares(local_clock),
                scope='Priors: camera AWB partial adaptation; settlement sky-glow class prior; dipped-headlight use in precipitation / fog / '
                      'overcast dusk; snow depth class from cover and climate; lit-window shares by building class and local clock hour. '
                      'Not observed occupancy, photometry or snowpack.')


def resolve(scene, utc, weather='auto', time_of_day='keep', seed=0, snow_p=None):
    """snow_p: seasons v1 climatological snow-on-ground probability for the date (tools/seasons_v1.py); replaces the
    Koppen-class snowpack prior in 'auto'. weather='seasonal': only that climatological snowpack (no precipitation, fog
    or sky choice), used by run_dataset_export.py when no scenario is given and the seasonal draw says snow."""
    facts = scene_facts(scene); origin = scene['origin']; lat, lon = origin['latitude'], origin['longitude']
    base = datetime.datetime.fromisoformat(utc.replace('Z', '+00:00'))
    u, native_seed = _units([VERSION, facts['koppen'], round(lat, 4), round(lon, 4), utc, weather, time_of_day, int(seed)])
    v, _ = _units([VERSION, 'detail', utc, int(seed), weather])
    koppen = facts['koppen'] or ''; month = base.month; sea = season(lat, month)
    # ---- time of day
    time_class, when, achieved = None, base, True
    if time_of_day != 'keep':
        cls = time_of_day
        if cls == 'auto':
            cls = pick({'day': .52, 'golden': .12, 'dawn': .07, 'blue': .08, 'night': .21}, u[0])
        when, achieved = choose_time(lat, lon, base, cls, u[1], u[2]); time_class = cls
        if cls in ('dawn', 'golden', 'blue', 'dusk', 'golden_evening', 'blue_evening') and ((when.hour + when.minute / 60 + lon / 15) % 24) >= 12:
            time_class = {'dawn': 'dusk', 'golden': 'golden_evening', 'blue': 'blue_evening'}.get(cls, cls)
    sun = solar_altitude(lat, lon, when)
    solar_hour = (when.hour + when.minute / 60 + lon / 15) % 24
    if time_class is None:
        evening = solar_hour >= 12
        time_class = ('day' if sun >= 9 else ('golden_evening' if evening else 'golden') if sun >= 2.5 else ('dusk' if evening else 'dawn') if sun >= -3
                      else ('blue_evening' if evening else 'blue') if sun >= -8 else 'night' if sun < -12 else 'twilight')
    temp, month_mean = air_temp(koppen, lat, when, solar_hour)
    # ---- precipitation
    p_wet = precip_probability(koppen, sea)
    convective = koppen.startswith('A') or (sea == 'summer' and koppen[:1] in ('C', 'D', 'B'))
    if convective and 13 <= solar_hour <= 20: p_wet *= 1.4
    state = dict(precip='none', intensity=0., ground='dry', fog='none', cloud=None, lightning=False)
    forced = weather if weather in SCENARIOS else None
    if forced is None and weather not in ('auto', 'seasonal'):
        raise ValueError(f'unknown weather scenario {weather!r}')
    snow_climate = month_mean < 1.5 or temp < 1.
    if forced is None and weather == 'auto':
        if u[3] < p_wet:
            state['precip'] = 'snow' if temp < .5 else 'sleet' if temp < 2.5 else 'rain'
            state['intensity'] = [.3, .6, .9][0 if u[4] < .55 else 1 if u[4] < .87 else 2]
            if state['precip'] == 'rain' and convective and state['intensity'] >= .9 and 12 <= solar_hour <= 21:
                state['lightning'] = True
        elif u[3] < min(.55, p_wet * (2.2 if not koppen.startswith('B') else .7)):
            state['ground'] = 'wet_after_rain' if temp > 1 else 'dry'
    else:
        f = forced
        if f in ('drizzle', 'rain', 'heavy_rain', 'storm'):
            state.update(precip='rain', intensity={'drizzle': .25, 'rain': .6, 'heavy_rain': .9, 'storm': .95}[f], lightning=f == 'storm')
        elif f in ('snowfall', 'heavy_snow'):
            state.update(precip='snow', intensity=.55 if f == 'snowfall' else .9)
        elif f == 'after_rain':
            state['ground'] = 'wet_after_rain'
        elif f in ('snow', 'slush'):
            state['ground'] = 'snow' if f == 'snow' else 'slush'
        elif f in ('fog', 'mist', 'haze', 'dust'):
            state['fog'] = {'fog': 'radiation', 'mist': 'mist', 'haze': 'coastal_haze' if facts['coastal'] else 'haze', 'dust': 'dust'}[f]
        elif f == 'overcast':
            state['cloud'] = 'overcast'
    # snowpack on the ground: cold season of snow climates (or forced)
    snow_cover = 0.
    if forced in ('snow', 'snowfall', 'heavy_snow'):
        snow_cover = .85 + .15 * v[0]
    elif forced == 'slush':
        snow_cover = .3 + .2 * v[0]
    elif weather == 'seasonal' or (forced is None and (snow_climate if snow_p is None else snow_p > 0)):
        p_pack = max(0., min(.95, (-month_mean + .5) / 7.)) if koppen[:1] in ('D', 'E') else (.12 if month_mean < 3 else 0.)
        if snow_p is not None:   # seasons v1: degree-day snowpack climatology on CHELSA normals (date / place specific)
            p_pack = 1. if weather == 'seasonal' else float(snow_p)
        if state['precip'] == 'snow' or u[5] < p_pack:
            snow_cover = min(1., .45 + .55 * v[0] + (.2 if month_mean < -6 else 0.)) if temp < 2 else .25 + .3 * v[0]
    if state['precip'] in ('snow', 'sleet') and snow_cover == 0.:
        snow_cover = .35 + .4 * v[1] if state['precip'] == 'snow' else .15
    if snow_cover > 0 and state['ground'] == 'dry':
        state['ground'] = 'snow' if snow_cover >= .5 else 'snow_thin'
    if forced == 'slush':
        state['ground'] = 'slush'
    # ---- surface amounts
    I = state['intensity']; s = dict(wet=0., puddles=0., ripples=0., snow=0., slush=0., snowfall=0., spray=0.)
    if state['precip'] == 'rain':
        s.update(wet=min(1., .65 + .45 * I + .1 * v[2]), puddles=min(1., .15 + .8 * I + .1 * v[3]), ripples=I, spray=min(1., .3 + .8 * I))
        state['ground'] = 'puddled' if s['puddles'] > .45 else 'wet'
    elif state['precip'] == 'sleet':
        s.update(wet=.95, puddles=.45, ripples=.3, snowfall=.25 * I, spray=.6)
    elif state['precip'] == 'snow':
        s.update(snowfall=I, wet=.35)
    if state['ground'] == 'wet_after_rain':
        dry = .45 if sun > 25 and koppen[:1] in ('A', 'B') else .7
        s.update(wet=(.45 + .4 * v[2]) * dry / .7, puddles=.15 + .35 * v[3], spray=.3)
    if snow_cover > 0:
        s['snow'] = round(snow_cover, 3)
        # slush is churned snow near 0 C; in hard cold traffic packs snow instead (fades out between -6 and -15 C)
        cold = min(1., max(0., (temp + 15.) / 9.))
        s['slush'] = round(min(1., (.55 + .35 * v[4]) if temp > -6 else max(.05, (.35 + .2 * v[4]) * cold)), 3)
        if temp > 0: s['wet'] = max(s['wet'], .55); s['puddles'] = max(s['puddles'], .25 * (temp > 1.5)); s['spray'] = max(s['spray'], .4)
    if state['fog'] == 'radiation' or (forced is None and state['precip'] == 'none'):
        if state['fog'] == 'radiation':
            s['wet'] = max(s['wet'], .3)   # dew
    # ---- fog / haze
    if forced is None and weather == 'auto' and state['precip'] == 'none':
        humid = koppen[:1] in ('A', 'C', 'D') or facts['coastal']
        dawn = 4.5 <= solar_hour <= 9.5 and -6 <= sun <= 12
        p_rad = (.28 if sea in ('autumn', 'winter') else .14) if humid and dawn else 0.
        if koppen.startswith('BW') or koppen.startswith('BS'):
            p_dust = .3 if sea in ('spring', 'summer') else .15
        else:
            p_dust = 0.
        p_coast = .3 if facts['coastal'] else 0.
        r = u[6]
        if r < p_rad: state['fog'] = 'radiation'
        elif r < p_rad + p_dust: state['fog'] = 'dust'
        elif r < p_rad + p_dust + p_coast: state['fog'] = 'coastal_haze'
        elif r < p_rad + p_dust + p_coast + .1: state['fog'] = 'mist' if humid and sun < 20 else 'haze'
    fog = None; g0 = facts['terrain_min_asl_m']
    if state['fog'] == 'radiation':
        fog = dict(range_m=round(180 + 900 * v[5], 1), reference_asl_m=g0, scale_height_m=round(35 + 60 * v[6], 1), albedo=.97, phase=.35)
        s['wet'] = max(s['wet'], .3)
    elif state['fog'] == 'mist':
        fog = dict(range_m=round(1200 + 2500 * v[5], 1), reference_asl_m=g0, scale_height_m=round(120 + 200 * v[6], 1), albedo=.96, phase=.3)
    elif state['fog'] == 'coastal_haze':
        fog = dict(range_m=round(4000 + 9000 * v[5], 1), reference_asl_m=0., scale_height_m=round(350 + 500 * v[6], 1), albedo=.95, phase=.45)
    elif state['fog'] == 'haze':
        fog = dict(range_m=round(6000 + 10000 * v[5], 1), reference_asl_m=facts['ground_asl_m'], scale_height_m=round(700 + 900 * v[6], 1), albedo=.92, phase=.5)
    elif state['fog'] == 'dust':
        fog = dict(range_m=round(2500 + 8000 * v[5], 1), reference_asl_m=facts['ground_asl_m'], scale_height_m=round(1200 + 1300 * v[6], 1), albedo=.9, phase=.6,
                   dust=round(.6 + .4 * v[7], 3))
    if state['precip'] != 'none':
        if state['precip'] == 'rain':
            rng = 9000 - 7600 * I
        else:
            rng = 3000 - 2600 * I
        fog = dict(range_m=round(rng * (.85 + .3 * v[5]), 1), reference_asl_m=facts['ground_asl_m'], scale_height_m=1500., albedo=.96, phase=.3)
        state['fog'] = 'precipitation'
    # ---- clouds consistent with the weather
    cloud = state['cloud']; sky = None
    if state['precip'] == 'rain':
        cloud = 'storm' if state['lightning'] else 'overcast' if I >= .5 or v[0] < .5 else 'stratus'
    elif state['precip'] in ('snow', 'sleet'):
        cloud = 'overcast' if I >= .5 else 'stratus'
    elif state['fog'] == 'radiation':
        cloud = 'clear' if v[1] < .6 else 'cirrus'
    elif state['ground'] == 'wet_after_rain':
        cloud = 'broken' if v[1] < .6 else 'cumulus'
    if cloud is None:
        from sky_presets_v2 import choose
        sky = choose(facts['koppen'], lat, lon, when.strftime('%Y-%m-%dT%H:%M:%SZ'), seed, facts['ground_asl_m'])
        cloud = sky['preset']
    wind = 2 + 6 * v[2] + (6 if state['precip'] != 'none' else 0) + (8 if state['lightning'] else 0)
    wind_from = (270 if 25 <= abs(lat) <= 65 else 90) + 60 * (v[3] - .5)
    local_clock = (when.hour + when.minute / 60 + lon / 15) % 24
    night = sun < -4
    ev_v1 = exposure_ev100(sun, cloud, state['precip'], I, s['snow'], state['fog'], facts['street_lights'] > 0 or facts['buildings'] > 30)
    labels = dict(time_class=time_class, sun_altitude_deg=round(sun, 2), local_solar_hour=round(solar_hour, 2), season=sea,
                  koppen=facts['koppen'], air_temp_c=round(temp, 1), precipitation=state['precip'], precipitation_intensity=I,
                  lightning=state['lightning'], ground=state['ground'], snow_cover=s['snow'], fog=state['fog'],
                  visibility_m=fog['range_m'] if fog else None, cloud=cloud, wind_mps=round(wind, 1), night=night)
    from weather_exposure_v2 import model_ev100, camera_for as camera_v2
    ev, ev_terms = model_ev100(labels, facts)
    v2 = weather_v2_extras(facts, labels, s, local_clock, month_mean, [VERSION, 'v2', utc, int(seed), weather, time_of_day])
    labels['snow_depth_m'] = v2['snow_depth_m']
    return dict(version=VERSION, weather=weather, time_of_day=time_of_day, utc=when.strftime('%Y-%m-%dT%H:%M:%SZ'), time_achieved=achieved,
                seed=int(seed), native_seed=native_seed, scene_facts=facts, labels=labels, surface=s, fog_layer=fog, sky_choice=sky,
                wind_mps=round(wind, 2), wind_from_deg=round(wind_from % 360, 1), interior_activity=interior_activity(local_clock) if night or sun < 3 else None,
                exposure=camera_v2(ev), exposure_model=dict(ev100=ev, terms=ev_terms, ev100_v1_prior=ev_v1), v2=v2,
                precipitation_probability_prior=round(p_wet, 3),
                scope='Climatological scenario prior for dataset variety (Koppen class, hemisphere season, latitude, solar hour, elevation, open water). '
                      'Not a forecast, reanalysis or observed weather; intensities are appearance controls, not mm/h or snow depth.')


# ---------------------------------------------------------------------------------------------------------------------
# run_dataset_export.py integration
def add_arguments(p):
    p.add_argument('--weather', help="'auto' (climate/season/latitude/solar-hour sampler, needs --utc) or a scenario: " + ', '.join(SCENARIOS))
    p.add_argument('--weather-seed', type=int, default=0)
    p.add_argument('--time-of-day', choices=('keep', 'auto') + TIME_CLASSES, default='keep', help='Move --utc on its date to a sun-altitude class (needs --weather)')
    p.add_argument('--weather-exposure', action='store_true', help='Use the conditions EV100 prior for exposure/ISO/aperture')
    p.add_argument('--white-balance', type=float, help='weather v2: camera white balance K (default: conditions AWB prior)')
    p.add_argument('--white-tint', type=float, help='weather v2: camera white balance tint -1..1 (metered camera AWB)')
    for name in ('wet', 'puddles', 'rain-ripples', 'snow-cover', 'slush', 'snowfall', 'vehicle-spray', 'interior-lit', 'dust-haze'):
        p.add_argument('--' + name, type=float, help='weather v1 override 0..1' + (' (0..2)' if name == 'interior-lit' else ''))


def resolve_cli(a, scene_path, stamp, p):
    """Fill run_dataset_export arguments from the conditions (explicit flags always win). Returns state or None."""
    overrides = {k: getattr(a, k) for k in ('wet', 'puddles', 'rain_ripples', 'snow_cover', 'slush', 'snowfall', 'vehicle_spray', 'interior_lit', 'dust_haze')}
    if not a.weather:
        if a.time_of_day != 'keep':
            p.error('--time-of-day needs --weather (use --weather clear for dry conditions)')
        if all(v is None for v in overrides.values()):
            return None
        state = dict(version=VERSION, weather='manual', surface={}, labels={}, scene_facts={})
    else:
        if not a.utc:
            p.error('--weather needs --utc (the scenario date; --time-of-day can move the hour)')
        scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
        snow_p = None
        if getattr(a, 'seasonal_snow', 'off') != 'off' or a.weather == 'seasonal':   # seasons v1 climatological snowpack
            import seasons_v1
            snow_p = seasons_v1.snow_probability_at(scene, a.utc)
        state = resolve(scene, a.utc, a.weather, a.time_of_day, a.weather_seed, snow_p)
        a.utc = state['utc']
        lab = state['labels']; s = state['surface']
        if a.cloud_preset is None and a.weather != 'seasonal':
            cloud = lab['cloud']; a.cloud_preset = cloud
            if state.get('sky_choice'):
                sky = state['sky_choice']
                for option, key in [('cloud_coverage', 'coverage'), ('cloud_base', 'base_m'), ('cloud_wind', 'wind_mps'), ('cloud_wind_from', 'wind_from_deg'), ('cirrus_coverage', 'cirrus_coverage'), ('cloud_seed', 'seed')]:
                    if getattr(a, option) is None:
                        setattr(a, option, sky[key])
            elif cloud not in ('clear', 'storm'):
                if a.cloud_wind is None: a.cloud_wind = state['wind_mps']
                if a.cloud_wind_from is None: a.cloud_wind_from = state['wind_from_deg']
                if a.cloud_seed is None: a.cloud_seed = state['native_seed']
        if lab['precipitation'] in ('rain', 'sleet') and not a.storm_effects:
            a.storm_effects = True
            if a.rain_amount is None: a.rain_amount = round(min(1., .25 + .75 * lab['precipitation_intensity']), 3)
            if a.rain_wind is None: a.rain_wind = state['wind_mps']
            if a.rain_wind_from is None: a.rain_wind_from = state['wind_from_deg']
            if a.rain_seed is None: a.rain_seed = state['native_seed']
            if lab['lightning']: a.lightning = True
        fog = state.get('fog_layer')
        if fog and not a.fog_off:
            for option, key in [('fog_range', 'range_m'), ('fog_reference', 'reference_asl_m'), ('fog_height', 'scale_height_m'), ('fog_albedo', 'albedo'), ('fog_phase', 'phase')]:
                if getattr(a, option) is None:
                    setattr(a, option, fog[key])
            if a.dust_haze is None and fog.get('dust'):
                overrides['dust_haze'] = fog['dust']
        if a.weather_exposure:
            cam = state['exposure']; a.exposure, a.iso, a.aperture = cam['exposure_s'], cam['iso'], cam['aperture']
        mapping = dict(wet='wet', puddles='puddles', rain_ripples='ripples', snow_cover='snow', slush='slush', snowfall='snowfall', vehicle_spray='spray')
        for k, key in mapping.items():
            if overrides[k] is None:
                overrides[k] = s.get(key, 0.)
        if overrides['interior_lit'] is None and state.get('interior_activity') is not None:
            overrides['interior_lit'] = state['interior_activity']
    state['native'] = {k: v for k, v in overrides.items() if v is not None}
    state['camera_awb'] = {k: v for k, v in (('white_balance', getattr(a, 'white_balance', None)), ('white_tint', getattr(a, 'white_tint', None))) if v is not None}
    if state['camera_awb'] and not (1500 <= state['camera_awb'].get('white_balance', 6500) <= 15000 and -1 <= state['camera_awb'].get('white_tint', 0) <= 1):
        p.error('--white-balance 1500..15000 K, --white-tint -1..1')
    for k, v in state['native'].items():
        if not (math.isfinite(v) and 0 <= v <= (2 if k == 'interior_lit' else 1)):
            p.error(f'weather override {k} out of range')
    path = ROOT / 'Saved/Diagnostics' / f'weather_conditions_{stamp}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    state['conditions_file'] = path.as_posix()
    surf = state['native']
    if any(surf.get(k, 0) > 0 for k in ('wet', 'puddles', 'snow_cover', 'slush', 'snowfall')):
        from weather_mask_v1 import ensure
        mask, info = ensure(scene_path); state['surface_mask'] = dict(file=info['file'], sha256=info['sha256'])
    if (state.get('labels') or {}).get('sun_altitude_deg', 90.) < 3. and state.get('v2'):   # weather v2: road-class lamp supplement
        from street_lighting_v2 import ensure as lamps_ensure
        lamp_path, lamp_sha = lamps_ensure(scene_path); state['street_lighting_v2'] = dict(file=lamp_path.relative_to(ROOT).as_posix(), sha256=lamp_sha)
    path.write_text(json.dumps(state, indent=1) + '\n', encoding='utf-8')
    return state


def native_args(state, crowd=False):
    if not state:
        return []
    names = dict(wet='TTWxWet', puddles='TTWxPuddles', rain_ripples='TTWxRain', snow_cover='TTWxSnow', slush='TTWxSlush', snowfall='TTWxSnowfall',
                 vehicle_spray='TTWxSpray', interior_lit='TTWxInteriorLit', dust_haze='TTWxDust')
    out = [f'-{names[k]}={v}' for k, v in sorted(state['native'].items())]
    out.append('-TTWxConditions=' + state['conditions_file'])
    if state.get('surface_mask'):
        out += ['-TTWxMask=' + (ROOT / state['surface_mask']['file']).as_posix(), '-TTWxMaskSha=' + state['surface_mask']['sha256']]
    awb = state.get('camera_awb') or {}
    if 'white_balance' in awb: out.append(f"-TTWxWhiteBalance={awb['white_balance']}")
    if 'white_tint' in awb: out.append(f"-TTWxWhiteTint={awb['white_tint']}")
    if state.get('street_lighting_v2'):
        out += ['-TTWxStreetLightsV2=' + (ROOT / state['street_lighting_v2']['file']).as_posix(), '-TTWxStreetLightsV2Sha=' + state['street_lighting_v2']['sha256']]
    if state.get('native_seed') is not None:
        out.append(f'-TTWxSeed={state["native_seed"] % 100000}')
    if state.get('wind_mps') is not None:
        out += [f'-TTWxWind={min(60., state["wind_mps"])}', f'-TTWxWindFrom={state["wind_from_deg"]}']
    lab = state.get('labels') or {}
    if crowd and lab.get('precipitation') in ('rain', 'sleet', 'snow'):
        out.append(f'-TTCrowdRain={min(1., .3 + .7 * lab.get("precipitation_intensity", 0))}')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('utc'); ap.add_argument('--weather', default='auto')
    ap.add_argument('--time-of-day', default='keep'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    sc = json.loads(Path(a.scene).read_text(encoding='utf-8'))
    print(json.dumps(resolve(sc, a.utc, a.weather, a.time_of_day, a.seed), indent=1))
