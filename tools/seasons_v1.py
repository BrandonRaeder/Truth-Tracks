"""MIT. Seasons v1: generic phenology for any place and render date (docs/SEASONS_V1.md).

Imagery is captured on one date; a scene may be rendered on any other. This module models, per location, the yearly
course of
  * deciduous trees: budburst, full leaf, colour onset, leaf-fall end (winter-deciduous from a growing-degree-day /
    cooling model on the daily temperature curve; drought-deciduous from the dry season), the deciduous share of
    broadleaf / needleleaf trees (CGLS LC100 forest type in the scene, else a Koppen prior) and regional autumn palettes;
  * grass greenness (C3 / C4 temperature limitation x moisture limitation), forbs, fern die-back, evergreen winter tint;
  * the crop calendar (bare, emergence, green, ripe, stubble; summer crops, winter or spring cereals) with 3D crop height;
  * climatological snow-on-ground probability (degree-day snowpack ensemble on the monthly normals).
Inputs are the scene origin (latitude, longitude, elevation), its Koppen class, the CHELSA V2.1 1981-2010 monthly
temperature / precipitation normals at the origin (CC0, ~1 km, bounded HTTP range reads, cached), the scene's
CGLS forest type crop and its crop / grass scatter species. Nothing is location-specific.

The engine (TruthSeasons.cpp, -TTSeasons=<json>) evaluates the 365-day tables written here at its render date
(EnvironmentUtc, also on UI / dataset-session date changes) relative to the imagery acquisition date (also recorded),
and drives MPC_SeasonsV1 (tree foliage, GroundClassV3 vegetation classes), crop / grass scatter and understory v2.

    python tools/seasons_v1.py <scene.json> <utc> [--out file]     # print / write the per-run state
    python tools/seasons_v1.py <scene.json> --table                  # yearly summary (validation)
"""
import argparse
import datetime
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
VERSION = 'truthtracks_seasons_v1'
CATALOG = ROOT / 'data/providers/chelsa_monthly_v1.json'
MID = np.array([15.5, 45., 74.5, 105., 135.5, 166., 196.5, 227.5, 258., 288.5, 319., 349.5])  # mid-month day of year
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
SNOW_DAYS = 365


# ------------------------------------------------------------------------------------------------ inputs
def koppen_of(scene):
    sc = ((scene.get('ground_materials') or {}).get('surface_classes_v3') or {}).get('biome_detail') or {}
    if sc.get('koppen'):
        return sc['koppen']
    try:
        from sky_presets_v2 import scene_climate
        return scene_climate(scene)[0] or ''
    except Exception:
        return ''


def imagery_date(scene):
    """(date or None, json path) of the scene imagery acquisition, read generically from the prepared source metadata."""
    src = ((scene.get('terrain') or {}).get('imagery_source')) or {}
    cands = []
    for i, s in enumerate(src.get('sources') or []):
        for k in ('acquisition_datetime', 'acquisition_date'):
            if s.get(k):
                cands.append((str(s[k]), f'terrain.imagery_source.sources[{i}].{k}', int(s.get('contributed_pixels') or 0)))
    if src.get('primary_overpass'):
        po = src['primary_overpass']
        if isinstance(po, dict) and po.get('datetime'):
            cands.insert(0, (po['datetime'], 'terrain.imagery_source.primary_overpass.datetime', 1 << 62))
    for k in ('acquisition_datetime', 'acquisition_date'):
        if src.get(k):
            cands.append((str(src[k]), f'terrain.imagery_source.{k}', 0))
    best = None
    for text, path, weight in cands:
        try:
            d = datetime.date.fromisoformat(text[:10])
        except ValueError:
            continue
        if best is None or weight > best[2]:
            best = (d, path, weight)
    return (best[0], best[1]) if best else (None, None)


def _cache():
    from download_cache import DownloadCache
    return DownloadCache(ROOT / 'data/cache/http', int(2 * 1024 ** 3))


def chelsa_monthly(lat, lon):
    """Monthly mean temperature (C) and precipitation (mm) at the 30 arc-second cell (nearest valid within 1 cell)."""
    import rasterio
    from rasterio.windows import Window
    from bounded_cog import BoundedCOG
    catalog = json.loads(CATALOG.read_text(encoding='utf-8'))
    key = 'truthtracks://seasons-v1/chelsa-monthly/' + hashlib.sha256(json.dumps(
        {'v': 1, 'lat': round(lat, 4), 'lon': round(lon, 4), 'etags': [v['etag'] for v in catalog['variables'].values()]}, sort_keys=True).encode()).hexdigest()
    cache = _cache()
    try:
        hit = cache.get(key)
        if hit:
            return json.loads(hit[0].read_bytes())
        out = {'tas_c': [None] * 12, 'pr_mm': [None] * 12}
        for name, spec in catalog['variables'].items():
            remote = BoundedCOG(spec['url'], spec['bytes'], spec['etag'], cache, max_bytes=4 * 1024 ** 2)
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_CACHEMAX=16 * 1024 ** 2):
                with rasterio.open(spec['url'], opener=remote.open) as s:
                    if s.tags().get('variable') != spec['code'] or s.tags().get('version') != '2.1':
                        raise ValueError('CHELSA variable/version changed: ' + name)
                    row, col = s.index(lon, lat)
                    raw = s.read(1, window=Window(col - 1, row - 1, 3, 3), boundless=True, fill_value=spec['nodata']).astype(float)
            ok = raw != spec['nodata']
            if not ok.any():
                raise ValueError('no CHELSA land cell near the scene origin')
            v = raw[1, 1] if ok[1, 1] else raw[ok].mean()
            v = v * spec['scale'] + spec['offset']
            m = spec['month'] - 1
            if spec['code'] == 'tas':
                out['tas_c'][m] = round(v - 273.15, 2)
            else:
                out['pr_mm'][m] = round(v, 1)
        out.update(source='CHELSA V2.1 climatologies 1981-2010 (CC0-1.0, doi:10.16904/envidat.228.v2.1)', cell_arcsec=30)
        cache.put(key, json.dumps(out).encode())
        return out
    finally:
        cache.close()


def koppen_monthly(koppen, lat):
    """Offline fallback: class-typical temperature curve (weather_conditions_v1.CLIMATE_T) and a precipitation-regime prior."""
    from weather_conditions_v1 import CLIMATE_T
    cold, warm, _ = CLIMATE_T.get(koppen or '', (5, 20, 5))
    peak = 200 if lat >= 0 else 17
    tas = [(cold + warm) / 2 + (warm - cold) / 2 * math.cos(2 * math.pi * (d - peak) / 365.25) for d in MID]
    k = koppen or ''
    summer = [math.cos(2 * math.pi * (d - peak) / 365.25) for d in MID]   # +1 local summer
    if k.startswith('BW'):
        pr = [4.] * 12
    elif k.startswith('BS'):
        pr = [max(3., 30 + 25 * s) for s in summer]
    elif k.startswith('Cs') or k.startswith('Ds'):
        pr = [max(2., 50 - 48 * s) for s in summer]
    elif k[:1] == 'A' and k != 'Af' or k.startswith('Cw') or k.startswith('Dw'):
        pr = [max(5., 110 + 105 * s) for s in summer]
    else:
        pr = [80.] * 12
    return {'tas_c': [round(t, 2) for t in tas], 'pr_mm': [round(p, 1) for p in pr], 'source': 'Koppen class prior (offline fallback)'}


def climate(scene, koppen):
    o = scene['origin']
    try:
        return chelsa_monthly(o['latitude'], o['longitude'])
    except Exception as e:   # offline / no land cell: class prior
        c = koppen_monthly(koppen, o['latitude']); c['fallback_reason'] = str(e)[:200]
        return c


def daily(monthly):
    """Periodic 3-harmonic fit of 12 monthly means evaluated on days 1..365 (index = doy - 1)."""
    y = np.asarray(monthly, float); w = 2 * math.pi * MID / 365.
    A = np.column_stack([np.ones(12)] + [f(k * w) for k in (1, 2, 3) for f in (np.cos, np.sin)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    d = 2 * math.pi * (np.arange(1, 366) - .5) / 365.
    B = np.column_stack([np.ones(365)] + [f(k * d) for k in (1, 2, 3) for f in (np.cos, np.sin)])
    return B @ coef


def thornthwaite(tas, lat):
    """Monthly potential evapotranspiration (mm), Thornthwaite 1948 with day-length correction."""
    t = np.maximum(np.asarray(tas, float), 0.)
    I = float(np.sum((t / 5.) ** 1.514)) or 1e-6
    a = 6.75e-7 * I ** 3 - 7.71e-5 * I ** 2 + 1.792e-2 * I + .49239
    pet = np.where(t > 26.5, -415.85 + 32.24 * t - .43 * t * t, 16. * (10. * t / I) ** a)
    return np.maximum(pet, 0.) * np.array([daylength(lat, d) / 12. for d in MID]) * DAYS / 30.


def daylength(lat, doy):
    decl = 23.44 * math.sin(math.radians(360. / 365. * (doy - 81)))
    x = -math.tan(math.radians(lat)) * math.tan(math.radians(decl))
    return 24. if x <= -1 else 0. if x >= 1 else 24. / math.pi * math.acos(x)


def forest_type_shares(scene):
    """Counts of CGLS LC100 forest-type codes over the scene crop (0 unknown, 1 ENF, 2 EBF, 3 DNF, 4 DBF, 5 mixed)."""
    ft = scene.get('forest_type') or {}
    try:
        g = json.loads((ROOT / ft['file']).read_text(encoding='utf-8'))['grid']
        a = np.asarray(g['classes'], int).ravel()
        return {c: int((a == c).sum()) for c in range(6)}
    except Exception:
        return {c: 0 for c in range(6)}


def scatter_species(scene):
    out = {}
    for g in (scene.get('crop_scatter_v1') or {}).get('groups') or []:
        sp = str(g.get('species') or '')
        if sp:
            out[sp] = out.get(sp, 0) + int(g.get('count') or 0)
    return out


# ------------------------------------------------------------------------------------------------ helpers
def smooth(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0., 1.)
    return t * t * (3. - 2. * t)


def causal_mean(x, days):
    """Mean over the preceding `days` (circular year)."""
    xx = np.concatenate([x[-days:], x]); c = np.cumsum(np.concatenate([[0.], xx]))
    return (c[days + 1:] - c[1:-days]) / days if days > 0 else x


def first_after(mask, start):
    """First circular index >= start where mask is True (returns an unwrapped index >= start), or None."""
    n = len(mask)
    for k in range(n):
        if mask[(start + k) % n]:
            return start + k
    return None


def dry_run(P, PET):
    """Longest circular run of dry months (P < 0.5 PET and P < 60 mm): (start month index, length in months)."""
    dry = [bool(p < .5 * e and p < 60.) for p, e in zip(P, PET)]
    if all(dry):
        return 0, 12
    best = (0, 0)   # (length, start)
    for s in range(12):
        if dry[s] and not dry[s - 1]:
            n = 0
            while n < 12 and dry[(s + n) % 12]:
                n += 1
            if n > best[0]:
                best = (n, s)
    return best[1], best[0]


# ------------------------------------------------------------------------------------------------ model
def tree_events(T, P, PET, lat, koppen):
    """Deciduous-tree events as monotonic days of year (may exceed 365): (mode, [budburst, full leaf, colour onset, leaf-fall end])."""
    Tmin, Tmax = float(T.min()), float(T.max())
    if Tmin < 8.5 and Tmax > 9.:
        i0 = int(np.argmin(T))                       # coldest day: forcing accumulates from here
        Tr = np.roll(T, -i0)
        gdd = np.cumsum(np.maximum(Tr - 5., 0.))
        bb = int(np.searchsorted(gdd, 130.)); full = int(np.searchsorted(gdd, 360.))
        peak = int(np.argmax(Tr))
        thr = min(15.5, Tmax - 4.)
        on = first_after(Tr < thr, max(peak, bb + 75))
        on = on if on is not None else bb + 150
        end = first_after(Tr < thr - 7.5, on + 20)
        end = min(end if end is not None else on + 45, on + 50)
        ev = [i0 + bb + 1, i0 + full + 1, i0 + on + 1, i0 + end + 1]
        return 'winter', [float(e) for e in ev]
    s, n = dry_run(P, PET)
    if 3 <= n <= 8:   # seasonal drought with a real wet season (longer: arid, rain-pulse / evergreen sclerophyll)
        # drought-deciduous: browning / leaf fall early in the dry season, pre-rain flush at its end (previous cycle)
        start = float(MID[s] - 15.); stop = start + n * 30.4
        on = start + 10.; end = on + 45.
        bb = stop - 7. - 365.
        return 'dry', [bb, bb + 25., on, end]
    return 'evergreen', [-400., -390., 1000., 1010.]


SHARE_PRIOR_WINTER = [('E', .98), ('D', .95), ('Cfb', .9), ('Cfc', .9), ('Cfa', .75), ('Cw', .6), ('Cs', .35), ('BSk', .8), ('BWk', .8)]
SHARE_PRIOR_DRY = [('Aw', .6), ('As', .55), ('Am', .2), ('BSh', .65), ('BWh', .5), ('Cw', .45)]


def share_prior(koppen, mode):
    table = SHARE_PRIOR_WINTER if mode == 'winter' else SHARE_PRIOR_DRY if mode == 'dry' else []
    for k, v in table:
        if koppen.startswith(k):
            return v
    return .5 if mode in ('winter', 'dry') else .02


def deciduous_shares(scene, koppen, mode):
    c = forest_type_shares(scene)
    prior = share_prior(koppen, mode)
    bl_known = c[2] + c[4]; nl_known = c[1] + c[3]
    # forest cells only (code 0 = no forest / unknown); mixed cells keep the climate prior
    bl = (c[4] + prior * c[5]) / max(bl_known + c[5], 1)
    w = min(1., (bl_known + c[5]) / 40.)
    share_bl = w * bl + (1 - w) * prior if mode != 'evergreen' else 0.
    nl_prior = .5 if koppen in ('Dwc', 'Dwd', 'Dfd') else .03
    share_nl = ((c[3] + nl_prior * 40) / (nl_known + 40)) if mode == 'winter' else 0.   # sparse code-3 cells are mostly noise
    return round(float(share_bl), 3), round(float(share_nl), 3), c


def autumn_region(lat, lon, mode):
    """Coarse biogeographic autumn palette prior: (red share multiplier, brown bias). Red foliage (maples, sumac, sweetgum,
    tupelo) dominates eastern North America and East Asia; Europe and most others turn yellow / brown; drought-deciduous
    stands brown off."""
    if mode == 'dry':
        return .2, .8
    if lat >= 25 and -100 <= lon <= -52 and lat <= 56:
        return 3.0, .1
    if 22 <= lat <= 50 and 100 <= lon <= 146:
        return 2.6, .1
    if lat <= -35 and -76 <= lon <= -60:   # Nothofagus (lenga / nire) reds
        return 2.0, .15
    return 1.0, .25


GRASS_C4 = {'grass_tallgrass_prairie': 1., 'grass_savanna_tussock': 1., 'grass_arid_sparse': .6, 'grass_temperate_meadow': .1,
            'grass_temperate_lawn': .05, 'grass_alpine_tussock': 0., 'grass_tundra_sedge': 0., 'grass_wetland_sedge': .2}
# Dormant (cured) colour per grass type, linear albedo: warm-season tallgrass cures copper / russet, cool-season straw.
GRASS_DORMANT = {'grass_tallgrass_prairie': (.30, .17, .09), 'grass_savanna_tussock': (.36, .27, .14), 'grass_arid_sparse': (.34, .27, .17),
                 'grass_temperate_meadow': (.30, .24, .13), 'grass_temperate_lawn': (.22, .19, .11), 'grass_alpine_tussock': (.30, .25, .15),
                 'grass_tundra_sedge': (.25, .19, .11), 'grass_wetland_sedge': (.28, .21, .11)}
GRASS_GREEN = (.075, .125, .035)


def grass_curves(T, P, PET, koppen):
    """Daily greenness 0..1 of C3 and C4 grass: temperature (20-day causal mean) x moisture (30-day P / PET)."""
    Tl = causal_mean(T, 20)
    Pd = causal_mean(np.repeat(P / DAYS, DAYS.astype(int)), 30)
    Ed = causal_mean(np.repeat(PET / DAYS, DAYS.astype(int)), 30)
    m = Pd / np.maximum(Ed, .3)
    gM = smooth(.12, .5, m)
    c3 = smooth(1., 7., Tl) * (1. - .35 * smooth(26., 32., Tl)) * gM
    # warm-season (C4) grass greens late and cures early: higher thresholds on the cooling limb (first frosts, short days)
    rising = np.roll(Tl, -10) >= np.roll(Tl, 10)
    c4 = np.where(rising, smooth(10., 17., Tl), smooth(14., 19.5, Tl)) * gM
    return np.clip(c3, .03, 1.), np.clip(c4, .03, 1.), gM


def crop_calendar(T, P, PET, lat, koppen, crop):
    """Daily stage (0 bare, 1 emergence, 2 green, 3 ripe, 4 stubble; continuous) and 3D height fraction for a crop."""
    stage = np.zeros(365); height = np.zeros(365)
    Tmin = float(T.min())
    i0 = int(np.argmin(T)); Tr = np.roll(T, -i0)
    winter_cereal = crop in ('wheat', 'barley', 'cereal') and Tmin > -9. and float(T.max()) > 12.
    spring_cereal = crop in ('wheat', 'barley', 'cereal') and not winter_cereal
    summer = not (winter_cereal or spring_cereal)

    def paint(sow, emerge, closure, ripe, harvest, tillage):
        """Unrolled indices relative to the coldest day; fill stage/height over one cycle starting at `tillage`."""
        for k in range(365):
            t = tillage + k   # unrolled day relative to i0
            if t < sow:
                s, h = 0., 0.   # tilled bare soil
            elif t < emerge:
                s, h = 0. + (t - sow) / max(emerge - sow, 1) * .8, 0.
            elif t < closure:
                f = (t - emerge) / max(closure - emerge, 1); s, h = 1. + f, .08 + .92 * f ** 1.4
            elif t < ripe:
                s, h = 2., 1.
            elif t < harvest:
                s, h = 2. + min(1., (t - ripe) / 18.), 1.
            else:
                s, h = 4., 0.
            stage[(i0 + t) % 365] = s; height[(i0 + t) % 365] = h

    if summer:
        sow_t = 12.5 if crop in ('corn', 'maize', 'summer', 'soy', 'sorghum') else 10.
        warm = Tr >= sow_t
        s, n = dry_run(P, PET)
        if warm.all():   # no cold season: rain-fed crop at the onset of the rains (after the longest dry run), else year-round green
            if n >= 3:
                sow = int(MID[(s + n) % 12] - 15. - i0) % 365
                D = 120; paint(sow, sow + 10, sow + 50, sow + 95, sow + D, sow - 15)
            else:
                stage[:] = 2.; height[:] = 1.
            return stage, height, 'rainfed_tropical' if n >= 3 else 'continuous'
        sow = first_after(warm, 0)
        stop = first_after(Tr < 10., sow + 60) or (sow + 200)
        D = int(min(150, max(80, stop - sow + 5)))
        paint(sow, sow + 10, sow + int(.42 * D), sow + int(.78 * D), sow + D + 18, sow - 20)
        return stage, height, 'summer'
    if winter_cereal:
        # sown when autumn cools below 12 C, small green over winter, regrows above 5 C, ripe ~1150 GDD0 after regrowth
        peak = int(np.argmax(Tr))
        sow = first_after(Tr < 12., peak) or (peak + 90)
        regrow = first_after(Tr > 5., 0) if Tmin < 5. else 0
        gdd = np.cumsum(np.maximum(Tr[regrow:], 0.))
        ripe = regrow + int(np.searchsorted(gdd, 1150.)); harvest = ripe + 22
        for t in range(sow - 365, sow):
            if t < sow - 365 + 14: st, h = .5, 0.
            elif t < regrow: st, h = 1.2, .1
            elif t < regrow + 45: f = (t - regrow) / 45.; st, h = 1.2 + .8 * f, .1 + .9 * f
            elif t < ripe: st, h = 2., 1.
            elif t < harvest: st, h = 2. + min(1., (t - ripe) / 12.), 1.
            elif t < sow - 25: st, h = 4., 0.
            else: st, h = 0., 0.
            stage[(i0 + t) % 365] = st; height[(i0 + t) % 365] = h
        return stage, height, 'winter_cereal'
    sow = first_after(Tr >= 7., 0) or 120
    gdd = np.cumsum(np.maximum(np.roll(Tr, -sow), 0.))
    ripe = sow + int(np.searchsorted(gdd, 1250.)); harvest = ripe + 20
    paint(sow, sow + 12, sow + 50, ripe, harvest, sow - 20)
    return stage, height, 'spring_cereal'


# Crop stage colours, linear albedo (bare, emergence, green, ripe, stubble): literature-range canopy / soil reflectance priors.
CROP_COLOURS = {
    'summer': [(.090, .072, .055), (.080, .080, .050), (.045, .088, .026), (.20, .16, .085), (.19, .165, .12)],
    'cereal': [(.090, .072, .055), (.070, .088, .045), (.050, .092, .030), (.31, .245, .11), (.29, .245, .15)],
}


def snow_probability(T, P, years=120, seed=7):
    """Daily probability (0..1) of a lasting snowpack (> 8 mm SWE ~ 3 cm) from a degree-day ensemble: daily temperature =
    normal + AR(1) synoptic anomaly (sd 4.5 K, lag-1 0.75); precipitation on Poisson wet days (monthly totals); snow below
    +1 C; melt 3.5 mm / K / day above 0 C. Spun up one year; deterministic seed."""
    rng = np.random.default_rng(seed)
    pr_day = np.repeat(P / DAYS, DAYS.astype(int))
    wet_p = np.clip(.15 + pr_day / 8., .1, .65)
    swe = np.zeros(years); a = np.zeros(years); on = np.zeros(365)
    for rep in range(2):
        for d in range(365):
            a = .75 * a + rng.normal(0., 4.5 * math.sqrt(1 - .75 ** 2), years)
            t = T[d] + a
            wet = rng.random(years) < wet_p[d]
            amt = np.where(wet, pr_day[d] / wet_p[d], 0.)
            swe += np.where(t < 1., amt, 0.)
            swe = np.maximum(0., swe - 3.5 * np.maximum(t, 0.))
            if rep:
                on[d] = float((swe > 8.).mean())
    return on


_MODELS = {}


def model(scene):
    key = (scene.get('name'), id(scene))
    if key not in _MODELS:
        _MODELS[key] = _model(scene)
    return _MODELS[key]


def _model(scene):
    o = scene['origin']; lat, lon = float(o['latitude']), float(o['longitude'])
    elev = float(o.get('altitude_m', o.get('altitude', 0.)) or 0.)
    koppen = koppen_of(scene)
    clim = climate(scene, koppen)
    tas, pr = np.asarray(clim['tas_c'], float), np.asarray(clim['pr_mm'], float)
    pet = thornthwaite(tas, lat)
    T = daily(tas)
    mode, ev = tree_events(T, pr, pet, lat, koppen)
    share_bl, share_nl, ft = deciduous_shares(scene, koppen, mode)
    red, brown = autumn_region(lat, lon, mode)
    kinds = (scene.get('canopy_trees_v1') or {}).get('kinds') or {}
    if not sum(kinds.values()):
        kinds = {}
        for t in (scene.get('vegetation') or {}).get('instances') or []:
            kinds[t.get('kind') or 'broadleaf'] = kinds.get(t.get('kind') or 'broadleaf', 0) + 1
    n_trees = max(sum(kinds.values()), 1)
    area_share = (share_bl * kinds.get('broadleaf', 0) + share_nl * kinds.get('conifer', 0)) / n_trees if sum(kinds.values()) else share_bl
    c3, c4, gM = grass_curves(T, pr, pet, koppen)
    species = scatter_species(scene)
    grass_types = {k: v for k, v in species.items() if k.startswith('grass_')}
    tot = sum(grass_types.values())
    c4_share = sum(GRASS_C4.get(k, .3) * v for k, v in grass_types.items()) / tot if tot else (.8 if koppen[:1] == 'A' else .2 if koppen[:1] in 'CD' else .5)
    grass = (1 - c4_share) * c3 + c4_share * c4
    forb = np.clip(np.minimum(smooth(3., 9., causal_mean(T, 15)), smooth(.1, .45, gM)), .1, 1.)
    fern = np.clip(.2 + .8 * smooth(-1., 6., causal_mean(T, 25)) * (.4 + .6 * gM), .2, 1.)
    # evergreen fern share (sword / deer / Christmas ferns keep their fronds where winters are mild; bracken, lady and
    # ostrich ferns die back): by the coldest daily mean; the rest browns and collapses as the fern factor falls
    fern_evergreen = float(np.clip(.05 + .85 * smooth(-6., 2., float(T.min())), .05, .9))
    evergreen_winter = .7 * smooth(3., -10., causal_mean(T, 15))
    crops = {}
    crop_kinds = sorted({k for k in species if not k.startswith('grass_') and k not in ('hay', 'rice', 'vine', 'vineyard')}) or []
    main_crop = max(((v, k) for k, v in species.items() if k in crop_kinds), default=(0, None))[1]
    if main_crop is None:
        main_crop = 'wheat' if (koppen.startswith('Cs') or koppen in ('Cfb', 'Cfc')) else 'corn'
    for c in sorted(set(crop_kinds) | {main_crop}):
        st, h, system = crop_calendar(T, pr, pet, lat, koppen, c)
        crops[c] = dict(system=system, stage=[round(float(x), 3) for x in st], height=[round(float(x), 3) for x in h],
                        colours=CROP_COLOURS['cereal' if 'cereal' in system else 'summer'])
    # scene-mean deciduous leaf presence / autumn colour (jitter-smoothed, as the tree material evaluates them)
    pres, aut = canopy_curves(ev, jitter=7.)
    snow = snow_probability(T, pr)
    return dict(lat=lat, lon=lon, elevation_m=elev, koppen=koppen, climate=clim, pet_mm=[round(float(x), 1) for x in pet],
                trees=dict(mode=mode, events_doy=[round(e, 1) for e in ev], jitter_days=7., share_broadleaf=share_bl, share_needle=share_nl,
                           red_share=red, brown_bias=brown, deciduous_area_share=round(float(area_share), 3), tree_kinds=kinds, forest_type_counts=ft),
                grass=dict(c4_share=round(float(c4_share), 3), types={k: dict(dormant=GRASS_DORMANT.get(k, (.30, .24, .13)), c4=GRASS_C4.get(k, .3)) for k in grass_types},
                           dormant=GRASS_DORMANT.get(max(grass_types, key=grass_types.get), (.30, .24, .13)) if grass_types else ((.30, .17, .09) if c4_share > .6 else (.30, .24, .13)),
                           green=GRASS_GREEN),
                main_crop=main_crop, crops=crops, ferns=dict(evergreen_share=round(fern_evergreen, 3)),
                table=dict(grass=_r(grass), c3=_r(c3), c4=_r(c4), forb=_r(forb), fern=_r(fern), evergreen_winter=_r(evergreen_winter),
                           presence=_r(pres), autumn=_r(aut), snow_probability=_r(snow), temperature_c=[round(float(x), 2) for x in T]))


def _r(a):
    return [round(float(x), 3) for x in a]


def canopy_curves(ev, jitter=7.):
    """Mean leaf presence and autumn-colour progress over trees whose events are jittered ~N(0, jitter) days (as the
    material: per-tree triangular jitter 1.7 * jitter * (h2 + h3 - 1))."""
    d = np.arange(1, 366, dtype=float)
    js = np.linspace(-1., 1., 41); w = 1. - np.abs(js); w /= w.sum(); js = js * 1.7 * jitter
    pres = np.zeros(365); aut = np.zeros(365)
    for j, wj in zip(js, w):
        for off in (-365., 0., 365.):
            E = np.asarray(ev) + j + off
            t = d
            grow = smooth(E[0], E[1], t)
            fall = 1. - smooth(E[2] + .4 * (E[3] - E[2]), E[3], t)
            inside = (t >= E[0] - 1) & (t <= E[3] + 1)
            pres += wj * np.where(inside, grow * fall, 0.)
            aut += wj * np.where(inside, smooth(E[2], E[2] + .6 * (E[3] - E[2]), t) * (t <= E[3]), 0.)
    if ev[0] < -300:   # evergreen mode: always in leaf
        pres[:] = 1.; aut[:] = 0.
    return np.clip(pres, 0, 1), np.clip(aut, 0, 1)


# ------------------------------------------------------------------------------------------------ per-run state
def resolve(scene, utc, seed=0, weather_state=None):
    m = model(scene)
    when = datetime.datetime.fromisoformat(utc.replace('Z', '+00:00'))
    doy = min(365, when.timetuple().tm_yday)
    img, img_path = imagery_date(scene)
    if img is None:   # no recorded date: the representative imagery season (hemisphere peak growing season)
        img_doy, img_rule = (196 if m['lat'] >= 0 else 15), 'assumed: hemisphere peak growing season (no imagery date recorded)'
    else:
        img_doy, img_rule = min(365, img.timetuple().tm_yday), img_path
    t = m['table']
    at = lambda name, d: t[name][d - 1]
    state = dict(render=dict(utc=utc, doy=doy, **{k: at(k, doy) for k in ('grass', 'forb', 'fern', 'presence', 'autumn', 'evergreen_winter', 'snow_probability')},
                             crop_stage=m['crops'][m['main_crop']]['stage'][doy - 1]),
                 imagery=dict(date=img.isoformat() if img else None, doy=img_doy, source=img_rule,
                              **{k: at(k, img_doy) for k in ('grass', 'presence', 'autumn')}, crop_stage=m['crops'][m['main_crop']]['stage'][img_doy - 1]))
    # snow on vegetation (canopy interception) from the run's weather state: falling snow loads every crown, a
    # lying snowpack keeps snow in the crowns only in sustained cold
    snow_veg = 0.
    if weather_state:
        lab = weather_state.get('labels') or {}; s = weather_state.get('surface') or weather_state.get('native') or {}
        cover = float(s.get('snow', s.get('snow_cover', 0.)) or 0.); fall = float(s.get('snowfall', 0.) or 0.)
        temp = lab.get('air_temp_c')
        cold = 1. if temp is None else float(smooth(1., -6., temp))
        snow_veg = round(max(.85 * fall, cover * (.25 + .5 * cold)) if cover > 0 or fall > 0 else 0., 3)
    out = dict(version=VERSION, scene=scene.get('name'), model=m, state=state, snow_on_vegetation=snow_veg,
               scope='Phenology prior from climate normals (CHELSA 1981-2010), Koppen class, latitude / hemisphere, CGLS forest type and '
                     'the scene crop / grass species; not observed phenology for the render year. Imagery colour is moved from its '
                     'acquisition-date state to the render-date state for vegetation classes only.')
    return out


def seasonal_snow(scene, utc, seed=0, model_out=None):
    """Climatological snow-on-ground draw for runs without a weather scenario: (bool, probability)."""
    m = (model_out or {}).get('model') or model(scene)
    when = datetime.datetime.fromisoformat(utc.replace('Z', '+00:00'))
    p = m['table']['snow_probability'][min(365, when.timetuple().tm_yday) - 1]
    u = int.from_bytes(hashlib.sha256(json.dumps([VERSION, 'snow', scene.get('name'), utc[:10], int(seed)]).encode()).digest()[:4], 'little') / 2 ** 32
    return u < p, p


def snow_probability_at(scene, utc):
    when = datetime.datetime.fromisoformat(utc.replace('Z', '+00:00'))
    return model(scene)['table']['snow_probability'][min(365, when.timetuple().tm_yday) - 1]


# ------------------------------------------------------------------------------------------------ run_dataset_export.py
DEFAULT = 'off'  # DEV: flipped to 'auto' once validated
def add_arguments(p):
    p.add_argument('--seasons', choices=('auto', 'off'), default=DEFAULT,
                   help="seasons v1 (docs/SEASONS_V1.md): render-date phenology relative to the imagery date; auto = on whenever --utc is given")
    p.add_argument('--seasonal-snow', choices=('auto', 'off'), default=DEFAULT,
                   help="seasons v1 climatological snowpack: drives the 'auto' weather snowpack and, without --weather, a snow-only "
                        "'seasonal' scenario drawn with the date's snow-on-ground probability")


def enabled(a):
    return bool(getattr(a, 'utc', None)) and getattr(a, 'seasons', 'off') != 'off' and not getattr(a, 'tracks_only', False)


def choose_weather(a, scene_loader):
    """No weather scenario and no manual surface overrides: draw the climatological snowpack for the date (weather='seasonal')."""
    if not enabled(a) or a.weather or getattr(a, 'seasonal_snow', 'off') == 'off':
        return None
    if any(getattr(a, k, None) is not None for k in ('wet', 'puddles', 'snow_cover', 'slush', 'snowfall')) or getattr(a, 'time_of_day', 'keep') != 'keep':
        return None
    snow, p = seasonal_snow(scene_loader(), a.utc, getattr(a, 'weather_seed', 0) or 0)
    if snow:
        a.weather = 'seasonal'
    return dict(snow=snow, probability=p)


def native(a, scene_loader, stamp, weather_state=None):
    """Write the per-run seasons file; returns a small summary with 'file' (for -TTSeasons) or None when off."""
    if not enabled(a):
        return None
    out = resolve(scene_loader(), a.utc, getattr(a, 'weather_seed', 0) or 0, weather_state)
    path = ROOT / 'Saved/Diagnostics' / f'seasons_{stamp}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, separators=(',', ':')) + '\n', encoding='utf-8')
    m = out['model']
    return dict(file=path.as_posix(), version=VERSION, state=out['state'], snow_on_vegetation=out['snow_on_vegetation'],
                koppen=m['koppen'], climate_source=m['climate']['source'], tree_mode=m['trees']['mode'],
                deciduous_area_share=m['trees']['deciduous_area_share'], main_crop=m['main_crop'])


def summary(out):
    m = out['model']; t = m['table']
    months = [int(MID[i]) for i in range(12)]
    rows = {k: [t[k][d - 1] for d in months] for k in ('temperature_c', 'grass', 'presence', 'autumn', 'snow_probability', 'fern', 'forb')}
    rows['crop_' + m['main_crop']] = [m['crops'][m['main_crop']]['stage'][d - 1] for d in months]
    return dict(scene=out['scene'], koppen=m['koppen'], lat=m['lat'], climate_source=m['climate']['source'], trees=m['trees'],
                grass_c4=m['grass']['c4_share'], crop_system={k: v['system'] for k, v in m['crops'].items()},
                monthly={k: [round(x, 2) for x in v] for k, v in rows.items()}, state=out['state'], snow_on_vegetation=out['snow_on_vegetation'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('scene', type=Path); ap.add_argument('utc', nargs='?', default='2026-07-15T16:00:00Z'); ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    sc = json.loads(a.scene.read_bytes())
    res = resolve(sc, a.utc)
    if a.out:
        a.out.write_text(json.dumps(res, separators=(',', ':')), encoding='utf-8')
    print(json.dumps(summary(res), indent=1))
