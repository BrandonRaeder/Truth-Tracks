"""MIT. Night v1: physically motivated night / twilight inputs from date, time and location (no location-specific code).

    night_v1.py show <scene.json> <utc> [--cloud fair] [--fps 30] [--sensor auto|<camera model>] [--agl 2]
    night_v1.py skyglow <lat> <lon>                      regional artificial sky brightness from VIIRS night lights

Used by tools/run_dataset_export.py (--night auto, the default whenever --utc puts the sun below +3 deg):
  * celestial      sun / moon altitude, azimuth, lunar phase and broadband moonlight (low-precision ephemeris, Schlyter;
                   the renderer computes its own lights with Astronomy Engine; this copy only feeds exposure priors / labels)
  * skyglow        zenith artificial sky luminance from the NASA Black Marble VNP46A2 gap-filled, BRDF-corrected VIIRS DNB
                   radiance (GIBS WMS, public domain) within 60 km: b = C * sum(R_i A_i (d_i^2 + d0^2)^-1.25 exp(-d_i / D)),
                   C fixed so a uniform saturated (38 nW cm-2 sr-1) field gives 18 mcd/m2 (dense city cores, SQM ~16.8);
                   cloud backscatter amplification; a horizon-glow direction (first azimuthal moment) for the sky shader.
                   Fallback without network: the settlement prior of weather_conditions_v1.sky_glow_mcd.
  * lamps          lamp-type priors for every street lamp (OSM light:method / lamp_type / light:colour first, else a
                   macro-region x road-class mix of HPS / LED 3000-6500 K / metal halide / fluorescent / LPS / mercury,
                   coherent within 150 m cells) -> data/night_v1/lamp_priors/<scene>_<sha16>.json (-TTNightLampPriors)
  * site lighting  railway platforms (poles every 12 m), surface car parks (30 m grid), industrial / railway yards
                   (15 m high masts on a 60 m grid, capped), fuel-station canopies, lit sports pitches (evening only),
                   merged with the weather v2 road-class lamp supplement into one sidecar (-TTWxStreetLightsV2)
  * interior       lit-window shares by building class and local civil clock (weather v2 table), via a conditions file
                   carrying a weather-v2 "v2" block (-TTWxConditions), so the native night layer runs without a weather
  * camera         exposure program: key luminance from moon + sky (natural + artificial) + twilight + street-lamp
                   illuminance; night AE bias -1 EV; shutter <= min(1/30 s, 1/fps), lens wide open, ISO up to the
                   sensor class limit; past the limit the frame is honestly under-exposed (and noisy: tools/sensor_noise_v1.py)
Everything is a prior with recorded provenance, not a measurement of a particular place / night.
"""
import argparse
import datetime
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
VERSION = 'truthtracks_night_v1'
OUT = ROOT / 'data/night_v1'
CACHE = ROOT / 'data/cache/night_v1'
R2D, D2R = 180 / math.pi, math.pi / 180


# ------------------------------------------------------------------------------------------------ ephemeris (low precision)
def _rev(x):
    return x % 360.


def _day_number(when):
    return (when - datetime.datetime(1999, 12, 31, tzinfo=datetime.timezone.utc)).total_seconds() / 86400.


def _kepler(M, e):
    E = M + e * R2D * math.sin(M * D2R) * (1 + e * math.cos(M * D2R))
    for _ in range(8):
        E = E - (E - e * R2D * math.sin(E * D2R) - M) / (1 - e * math.cos(E * D2R))
    return E


def _horizontal(ra, dec, lat, lon, when, gmst0):
    ut = when.hour + when.minute / 60 + when.second / 3600
    ha = _rev(gmst0 + ut * 15 + lon - ra)
    x = math.cos(ha * D2R) * math.cos(dec * D2R); y = math.sin(ha * D2R) * math.cos(dec * D2R); z = math.sin(dec * D2R)
    xh = x * math.sin(lat * D2R) - z * math.cos(lat * D2R); zh = x * math.cos(lat * D2R) + z * math.sin(lat * D2R)
    az = _rev(math.atan2(y, xh) * R2D + 180); alt = math.asin(max(-1., min(1., zh))) * R2D
    return alt, az


def celestial(lat, lon, when):
    """Sun / moon apparent position (deg, azimuth from north clockwise), lunar phase angle / illuminated fraction / visual
    magnitude and broadband horizontal-normal moonlight (lux, 0.26 lx at magnitude -12.74, the renderer's reference).
    Schlyter's method with the main lunar perturbations: ~0.2-0.5 deg, enough for illuminance priors."""
    d = _day_number(when)
    ecl = 23.4393 - 3.563e-7 * d
    ws = 282.9404 + 4.70935e-5 * d; es = .016709 - 1.151e-9 * d; Ms = _rev(356.0470 + .9856002585 * d)
    E = _kepler(Ms, es); xv = math.cos(E * D2R) - es; yv = math.sqrt(1 - es * es) * math.sin(E * D2R)
    lon_sun = _rev(math.atan2(yv, xv) * R2D + ws)
    xs, ys = math.cos(lon_sun * D2R), math.sin(lon_sun * D2R)
    ra_s = _rev(math.atan2(ys * math.cos(ecl * D2R), xs) * R2D); dec_s = math.asin(ys * math.sin(ecl * D2R)) * R2D
    Ls = _rev(Ms + ws); gmst0 = _rev(Ls + 180)
    sun_alt, sun_az = _horizontal(ra_s, dec_s, lat, lon, when, gmst0)
    sun_alt += _refraction(sun_alt)
    N = _rev(125.1228 - .0529538083 * d); i = 5.1454; w = _rev(318.0634 + .1643573223 * d); a = 60.2666; e = .0549; Mm = _rev(115.3654 + 13.0649929509 * d)
    E = _kepler(Mm, e); xv = a * (math.cos(E * D2R) - e); yv = a * math.sqrt(1 - e * e) * math.sin(E * D2R)
    v = math.atan2(yv, xv) * R2D; r = math.hypot(xv, yv)
    xh = r * (math.cos(N * D2R) * math.cos((v + w) * D2R) - math.sin(N * D2R) * math.sin((v + w) * D2R) * math.cos(i * D2R))
    yh = r * (math.sin(N * D2R) * math.cos((v + w) * D2R) + math.cos(N * D2R) * math.sin((v + w) * D2R) * math.cos(i * D2R))
    zh = r * math.sin((v + w) * D2R) * math.sin(i * D2R)
    lon_m = math.atan2(yh, xh) * R2D; lat_m = math.atan2(zh, math.hypot(xh, yh)) * R2D
    Lm = _rev(Mm + w + N); D = _rev(Lm - Ls); F = _rev(Lm - N)
    s = lambda deg: math.sin(deg * D2R)
    lon_m += (-1.274 * s(Mm - 2 * D) + .658 * s(2 * D) - .186 * s(Ms) - .059 * s(2 * Mm - 2 * D) - .057 * s(Mm - 2 * D + Ms) + .053 * s(Mm + 2 * D)
              + .046 * s(2 * D - Ms) + .041 * s(Mm - Ms) - .035 * s(D) - .031 * s(Mm + Ms) - .015 * s(2 * F - 2 * D) + .011 * s(Mm - 4 * D))
    lat_m += -.173 * s(F - 2 * D) - .055 * s(Mm - F - 2 * D) - .046 * s(Mm + F - 2 * D) + .033 * s(F + 2 * D) + .017 * s(2 * Mm + F)
    r += -.58 * math.cos((Mm - 2 * D) * D2R) - .46 * math.cos(2 * D * D2R)
    x = math.cos(lon_m * D2R) * math.cos(lat_m * D2R); y = math.sin(lon_m * D2R) * math.cos(lat_m * D2R); z = math.sin(lat_m * D2R)
    ye = y * math.cos(ecl * D2R) - z * math.sin(ecl * D2R); ze = y * math.sin(ecl * D2R) + z * math.cos(ecl * D2R)
    ra_m = _rev(math.atan2(ye, x) * R2D); dec_m = math.atan2(ze, math.hypot(x, ye)) * R2D
    moon_alt, moon_az = _horizontal(ra_m, dec_m, lat, lon, when, gmst0)
    moon_alt -= math.asin(1 / r) * R2D * math.cos(moon_alt * D2R)          # topocentric parallax
    moon_alt += _refraction(moon_alt)
    elong = math.acos(max(-1., min(1., math.cos((lon_sun - lon_m) * D2R) * math.cos(lat_m * D2R)))) * R2D
    phase = 180. - elong                                                   # phase angle (0 = full)
    frac = (1 + math.cos(phase * D2R)) / 2
    mag = -12.73 + .026 * abs(phase) + 4e-9 * phase ** 4                   # Allen
    mag += 5 * math.log10(r / 60.27)                                       # distance (earth radii, mean 60.27)
    half = .2591 * 60.27 / r                                               # apparent semi-diameter (deg)
    vis = min(max((moon_alt + half) / (2 * half), 0.), 1.); vis = vis * vis * (3 - 2 * vis)
    lux = .26 * 10 ** (-.4 * (mag + 12.74)) * vis
    return dict(sun_altitude_deg=round(sun_alt, 3), sun_azimuth_deg=round(sun_az, 3), moon_altitude_deg=round(moon_alt, 3),
                moon_azimuth_deg=round(moon_az, 3), moon_phase_angle_deg=round(phase, 2), moon_illuminated_fraction=round(frac, 4),
                moon_visual_magnitude=round(mag, 3), moon_normal_lux=round(lux, 5))


def _refraction(alt):
    if alt < -2:
        return 0.
    return 1.02 / math.tan((alt + 10.3 / (alt + 5.11)) * D2R) / 60.


def time_class(sun):
    return 'day' if sun >= 6 else 'golden' if sun >= 0 else 'civil_twilight' if sun >= -6 else 'nautical_twilight' if sun >= -12 \
        else 'astronomical_twilight' if sun >= -18 else 'night'


# ------------------------------------------------------------------------------------------------ regions / civil clock
# Coarse macro regions (lat/lon boxes, first match wins). Used only to choose broad priors (lamp mix, civil clock offset).
REGIONS = [
    ('east_asia_dev', (22., 46., 124., 146.)), ('china', (18., 54., 73., 124.)), ('south_asia', (5., 37., 60., 92.)),
    ('se_asia', (-11., 23., 92., 141.)), ('north_america', (32.5, 72., -170., -50.)), ('north_america', (24., 32.5, -100., -79.)),
    ('latin_america', (-56., 32.5, -118., -34.)), ('europe', (35., 72., -25., 45.)), ('mena', (12., 42., -18., 63.)),
    ('sub_saharan_africa', (-35., 15., -18., 52.)), ('oceania', (-48., -10., 112., 180.)), ('russia_central_asia', (42., 78., 45., 180.)),
]
DST_NORTH = ('north_america', 'europe')       # daylight saving (northern summer, approx. mid-March .. early November)


def region(lat, lon):
    for name, (s, n, w, e) in REGIONS:
        if s <= lat <= n and w <= lon <= e:
            return name
    return 'other'


def civil_hour(lat, lon, when):
    """Approximate local civil clock: zone = round(lon / 15) (China +8, South Asia +5.5), +1 h northern-summer DST in
    North America / Europe. A prior for occupancy schedules, not a time-zone database."""
    reg = region(lat, lon)
    off = 8. if reg == 'china' else 5.5 if reg == 'south_asia' and 68 <= lon <= 98 else float(round(lon / 15))
    if reg in DST_NORTH and (when.month, when.day) >= (3, 12) and (when.month, when.day) < (11, 4):
        off += 1
    return (when.hour + when.minute / 60 + off) % 24, off


# ------------------------------------------------------------------------------------------------ skyglow (VIIRS)
GIBS = 'https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi'
VIIRS_LAYER = 'VIIRS_SNPP_GapFilled_BRDF_Corrected_DayNightBand_Radiance'
COLORMAP = 'https://gibs.earthdata.nasa.gov/colormaps/v1.3/VIIRS_DayNightBand_At_Sensor_Radiance.xml'
VIIRS_DATES = ('2024-04-20', '2024-09-20', '2024-10-20')    # spring / autumn (no snow, short northern summer nights avoided)
SKY_R_KM, SKY_PX = 60., 256
SKY_D0_KM, SKY_DECAY_KM = 1., 150.
SATURATED_NW = 38.2                                          # colormap top class (>= 38.2 nW cm-2 sr-1)
SKY_C = 18. / (SATURATED_NW * 4 * math.pi)                   # mcd/m2 per (nW cm-2 sr-1 km2 km^-2.5): uniform saturated field -> 18
NATURAL_SKY_MCD = .2                                         # moonless natural zenith (airglow + starlight + zodiacal), ~21.6 mag/arcsec2
CLOUD_AMP = {'overcast': 3., 'stratus': 3., 'storm': 2.5, 'broken': 1.7, 'cumulus': 1.3, 'fair': 1.2, 'cirrus': 1.2, 'clear': 1., 'off': 1.}


def _fetch(url, binary=True):
    from download_cache import DownloadCache
    cache = DownloadCache(ROOT / 'data/cache/http')
    try:
        path, _ = cache.fetch(url, max_bytes=8 * 1024 ** 2)
        data = Path(path).read_bytes()
    finally:
        cache.close()
    return data


def _colormap():
    path = CACHE / 'viirs_dnb_colormap.json'
    if path.is_file():
        return {tuple(json.loads(k)): v for k, v in json.loads(path.read_text()).items()}
    root = ET.fromstring(_fetch(COLORMAP)); table = {}
    for cmap in root.iter('ColorMap'):
        if cmap.get('title') != 'Radiance':
            continue
        for e in cmap.iter('ColorMapEntry'):
            lo, hi = e.get('value').strip('[]()').split(',')
            lo, hi = float(lo), float(hi)
            rgb = tuple(int(c) for c in e.get('rgb').split(','))
            table[rgb] = (lo + hi) / 2 if hi < 1e5 else SATURATED_NW
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({json.dumps(list(k)): v for k, v in table.items()}))
    return table


def viirs_radiance(lat, lon):
    """Median VNP46A2 radiance (nW cm-2 sr-1) on a SKY_PX^2 lat/lon grid within SKY_R_KM; cached per 0.01 deg."""
    key = f'{lat:.2f}_{lon:.2f}_r{int(SKY_R_KM)}'
    npz = CACHE / f'viirs_{key}.npz'
    if npz.is_file():
        z = np.load(npz); return z['rad'], json.loads(str(z['meta']))
    from PIL import Image
    import io
    table = _colormap(); keys = np.array(list(table.keys()), float); vals = np.array(list(table.values()), float)
    dlat = SKY_R_KM / 111.32; dlon = SKY_R_KM / (111.32 * max(math.cos(lat * D2R), .05))
    bbox = (lat - dlat, lon - dlon, lat + dlat, lon + dlon)
    stack, urls = [], []
    for date in VIIRS_DATES:
        url = (f'{GIBS}?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&LAYERS={VIIRS_LAYER}&CRS=EPSG:4326&BBOX={bbox[0]:.5f},{bbox[1]:.5f},'
               f'{bbox[2]:.5f},{bbox[3]:.5f}&WIDTH={SKY_PX}&HEIGHT={SKY_PX}&FORMAT=image/png&STYLES=&TIME={date}')
        img = np.asarray(Image.open(io.BytesIO(_fetch(url))).convert('RGBA')).astype(float)
        rgb = img[..., :3].reshape(-1, 3); alpha = img[..., 3].reshape(-1)
        # exact colour lookup (palette PNG), nearest entry for any resampled colour; transparent = no data
        idx = np.argmin(((rgb[:, None, :] - keys[None, :, :]) ** 2).sum(-1), axis=1)
        rad = np.where(alpha > 0, vals[idx], np.nan).reshape(SKY_PX, SKY_PX)
        stack.append(rad); urls.append(url)
    rad = np.nanmedian(np.stack(stack), axis=0); rad = np.nan_to_num(rad, nan=0.)
    meta = dict(source='NASA Black Marble VNP46A2 (VIIRS DNB gap-filled, BRDF-corrected, lunar/atmosphere-corrected radiance) via NASA GIBS WMS',
                license='NASA Earth science data: public domain (no restrictions), credit NASA Black Marble / GIBS', layer=VIIRS_LAYER,
                dates=list(VIIRS_DATES), bbox_lat_lon=[round(b, 5) for b in bbox], pixels=SKY_PX, urls=urls,
                units='nW cm-2 sr-1 (colour classes decoded with the GIBS colormap; >= 38.2 saturated)')
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, rad=rad.astype(np.float32), meta=json.dumps(meta))
    return rad, meta


def skyglow(lat, lon):
    """Zenith artificial sky luminance (mcd/m2, clear sky) + horizon-glow azimuth / anisotropy from VIIRS radiance."""
    rad, meta = viirs_radiance(lat, lon)
    n = rad.shape[0]; dlat = SKY_R_KM / 111.32; dlon = SKY_R_KM / (111.32 * max(math.cos(lat * D2R), .05))
    ys = (np.arange(n) + .5) / n; north = (.5 - ys) * 2 * dlat * 111.32; east = (np.arange(n) + .5 - n / 2) / n * 2 * dlon * 111.32 * math.cos(lat * D2R)
    E, N = np.meshgrid(east, north); d = np.hypot(E, N)
    area = (2 * dlat * 111.32 / n) * (2 * dlon * 111.32 * math.cos(lat * D2R) / n)
    inside = d <= SKY_R_KM
    w = (d * d + SKY_D0_KM ** 2) ** -1.25 * np.exp(-d / SKY_DECAY_KM) * inside
    zen = float(SKY_C * (rad * area * w).sum())
    # horizon glow: slower distance falloff; first azimuthal moment gives a direction and an anisotropy 0..1
    wh = (d * d + SKY_D0_KM ** 2) ** -1. * np.exp(-d / SKY_DECAY_KM) * inside * (d > 2.)
    m = rad * area * wh; tot = float(m.sum()) + 1e-12
    ve, vn = float((m * E / np.maximum(d, 1e-6)).sum()), float((m * N / np.maximum(d, 1e-6)).sum())
    aniso = min(math.hypot(ve, vn) / tot, 1.); az = _rev(math.atan2(ve, vn) * R2D)
    local = float(rad[d <= 2.].mean()) if (d <= 2.).any() else 0.
    return dict(zenith_artificial_mcd_m2=round(zen, 4), horizon_glow_azimuth_deg=round(az, 1), horizon_glow_anisotropy=round(aniso, 3),
                local_radiance_nw=round(local, 2), radiance_10km_nw=round(float(rad[d <= 10.].mean()) if (d <= 10.).any() else 0., 3), saturated_fraction_10km=round(float((rad[d <= 10.] >= SATURATED_NW).mean()), 3),
                kernel=dict(radius_km=SKY_R_KM, d0_km=SKY_D0_KM, decay_km=SKY_DECAY_KM, exponent=-2.5, c=round(SKY_C, 6),
                            calibration='uniform saturated (38 nW) field = 18 mcd/m2 artificial zenith (dense city cores, SQM ~16.8); '
                                        'far field follows Walker-type d^-2.5'),
                provenance=meta)


def skyglow_or_prior(scene, cloud):
    o = scene['origin']; amp = CLOUD_AMP.get(cloud or 'fair', 1.)
    try:
        g = skyglow(o['latitude'], o['longitude']); g['source'] = 'viirs_vnp46a2'
    except Exception as error:   # offline / service error: settlement prior from the scene's own lamps and built area
        import weather_conditions_v1 as WX
        facts = WX.scene_facts(scene)
        zen = max(WX.sky_glow_mcd(facts, {'cloud': 'clear'}) - NATURAL_SKY_MCD, 0.)
        g = dict(zenith_artificial_mcd_m2=round(zen, 4), horizon_glow_azimuth_deg=0., horizon_glow_anisotropy=0., source='settlement_prior_fallback',
                 error=f'{type(error).__name__}: {error}'[:300])
    g['cloud'] = cloud; g['cloud_amplification'] = amp
    g['zenith_artificial_mcd_m2_cloud'] = round(min(g['zenith_artificial_mcd_m2'] * amp, 90.), 4)
    return g


# ------------------------------------------------------------------------------------------------ lamp types
LAMP_TYPES = {   # nominal CCT (K) of the light colour used by the renderer (blackbody chromaticity approximation)
    'hps': 2050, 'lps': 1800, 'mercury': 4800, 'metal_halide': 4000, 'fluorescent': 4300,
    'led_2700': 2700, 'led_3000': 3000, 'led_4000': 4000, 'led_5000': 5000, 'led_6500': 6200}
REGION_MIX = {   # broad 2020s street-lighting stock priors (LED conversion share, CCT preferences); not survey data
    'north_america': dict(hps=.33, metal_halide=.05, led_3000=.22, led_4000=.31, led_5000=.09),
    'europe': dict(hps=.32, lps=.02, metal_halide=.05, fluorescent=.03, led_2700=.06, led_3000=.26, led_4000=.26),
    'east_asia_dev': dict(hps=.08, metal_halide=.12, fluorescent=.08, led_3000=.07, led_4000=.36, led_5000=.29),
    'china': dict(hps=.33, metal_halide=.05, led_3000=.06, led_4000=.25, led_5000=.31),
    'latin_america': dict(hps=.5, mercury=.05, led_3000=.05, led_4000=.18, led_5000=.22),
    'south_asia': dict(hps=.3, mercury=.05, fluorescent=.1, led_4000=.11, led_5000=.33, led_6500=.11),
    'se_asia': dict(hps=.35, metal_halide=.05, fluorescent=.1, led_4000=.15, led_5000=.25, led_6500=.1),
    'mena': dict(hps=.5, metal_halide=.05, led_3000=.09, led_4000=.18, led_5000=.18),
    'sub_saharan_africa': dict(hps=.45, mercury=.05, fluorescent=.05, led_4000=.14, led_5000=.22, led_6500=.09),
    'oceania': dict(hps=.35, metal_halide=.05, led_3000=.18, led_4000=.36, led_5000=.06),
    'russia_central_asia': dict(hps=.55, mercury=.03, metal_halide=.02, led_4000=.16, led_5000=.24),
    'other': dict(hps=.45, metal_halide=.05, led_4000=.3, led_5000=.2),
}
MAJOR = ('motorway', 'trunk', 'primary', 'motorway_link', 'trunk_link', 'primary_link')
MINOR = ('residential', 'living_street', 'pedestrian', 'footway', 'path', 'service', 'unclassified')
METHOD_TAG = {'led': 'led', 'light_emitting_diode': 'led', 'high_pressure': 'hps', 'sodium': 'hps', 'high_pressure_sodium': 'hps',
              'low_pressure': 'lps', 'low_pressure_sodium': 'lps', 'mercury': 'mercury', 'metal-halide': 'metal_halide', 'metal_halide': 'metal_halide',
              'fluorescent': 'fluorescent', 'incandescent': 'led_2700', 'gas': 'led_2700', 'electric': None}


def _u(*parts):
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], 'little') / 2 ** 64


def _pick(mix, u):
    acc = 0.; tot = sum(mix.values())
    for k, v in mix.items():
        acc += v / tot
        if u < acc:
            return k
    return k


def _road_class_near(scene_roads, x, y):
    best, cls = 1e18, None
    for pts, c in scene_roads:
        if pts.size == 0:
            continue
        dd = float(((pts - (x, y)) ** 2).sum(1).min())
        if dd < best:
            best, cls = dd, c
    return cls if best < 40 ** 2 else None


def lamp_type(tags, reg, road_cls, cell_key, seed):
    tags = tags or {}
    method = (tags.get('light:method') or tags.get('lamp_type') or tags.get('lamp_mount:type') or '').lower().replace(' ', '_')
    colour = (tags.get('light:colour') or tags.get('light:color') or '').lower()
    if method in METHOD_TAG and METHOD_TAG[method]:
        t = METHOD_TAG[method]
        if t == 'led':
            t = 'led_3000' if colour in ('warm_white', 'yellow', 'orange') else 'led_5000' if colour in ('cold_white', 'blue', 'bluish') else 'led_4000'
        return t, 'osm_tag'
    if colour in ('orange', 'yellow', 'amber'):
        return 'hps', 'osm_colour'
    mix = dict(REGION_MIX.get(reg, REGION_MIX['other']))
    if road_cls in MAJOR:
        for k in mix:
            mix[k] *= 1.3 if k in ('hps', 'metal_halide') else 1.
    elif road_cls in MINOR:
        for k in mix:
            mix[k] *= 1.15 if k.startswith('led') else 1.
    return _pick(mix, _u(seed, 'lamp', cell_key)), 'regional_prior'


def lamp_priors(scene):
    """Per-fixture lamp type / CCT for the scene's street_lighting fixtures (index order)."""
    o = scene['origin']; reg = region(o['latitude'], o['longitude'])
    roads = [(np.asarray([p[:2] for p in r.get('points') or []], float), (r.get('tags') or {}).get('highway')) for r in scene.get('roads') or []]
    out, counts = [], {}
    for i, f in enumerate((scene.get('street_lighting') or {}).get('fixtures') or []):
        x, y = f['position'][0], f['position'][1]
        cell = (int(math.floor(x / 150.)), int(math.floor(y / 150.)))
        cls = _road_class_near(roads, x, y)
        t, src = lamp_type(f.get('tags'), reg, cls, (cell, cls), scene.get('name', ''))
        k = LAMP_TYPES[t] + (round((_u(scene.get('name', ''), 'cct', i) - .5) * 200) if t.startswith('led') else 0)
        out.append(dict(index=i, lamp_type=t, temperature_k=k, lumens=float(f.get('lumens') or 8000), source=src))
        counts[t] = counts.get(t, 0) + 1
    return out, dict(region=reg, counts=counts)


# ------------------------------------------------------------------------------------------------ site lighting from OSM
def _osm_xml(scene):
    src = scene.get('source') or {}
    for cand in (src.get('preserved_file'), src.get('raw_sha256') and f"data/osm_sources/{src['raw_sha256']}.xml",
                 src.get('raw_sha256') and f"data/cache/http/blobs/{src['raw_sha256']}", src.get('raw_file')):
        if cand:
            p = Path(cand) if Path(cand).is_absolute() else ROOT / cand
            if p.is_file():
                return p
    url = src.get('request_url') or ''
    if url.startswith('https://api.openstreetmap.org/api/0.6/map?bbox='):   # evicted cache blob: fetch the same extract again
        try:
            from download_cache import DownloadCache
            cache = DownloadCache(ROOT / 'data/cache/http')
            try:
                path, _ = cache.fetch(url, max_bytes=64 * 1024 ** 2)
            finally:
                cache.close()
            return Path(path)
        except Exception:
            return None
    return None


def _osm_ways(scene):
    path = _osm_xml(scene)
    if path is None:
        return [], None
    from prepare_scene import local_point
    o = scene['origin']; lat0, lon0 = o['latitude'], o['longitude']
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return [], str(path)
    nodes = {}
    for n in root.iter('node'):
        nodes[n.get('id')] = local_point(float(n.get('lat')), float(n.get('lon')), lat0, lon0, None)[:2]
    ways = []
    for w in root.iter('way'):
        tags = {t.get('k'): t.get('v') for t in w.iter('tag')}
        if not tags:
            continue
        pts = [nodes[nd.get('ref')] for nd in w.iter('nd') if nd.get('ref') in nodes]
        if len(pts) >= 2:
            ways.append(dict(id=w.get('id'), tags=tags, pts=np.asarray(pts, float)))
    return ways, str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _site_kind(t):
    if t.get('lit') == 'no':
        return None
    if t.get('railway') == 'platform' or t.get('public_transport') == 'platform' and t.get('train') == 'yes':
        return 'platform'
    if t.get('amenity') == 'parking' and t.get('parking', 'surface') in ('surface', 'yes') and t.get('access') != 'private':
        return 'parking'
    if t.get('amenity') == 'fuel':
        return 'fuel'
    if t.get('landuse') in ('industrial', 'railway') or t.get('man_made') == 'works' or t.get('industrial') in ('port', 'depot', 'rail_yard'):
        return 'yard'
    if t.get('leisure') in ('pitch', 'stadium', 'sports_centre') and t.get('lit') == 'yes':
        return 'pitch'
    return None


SITE = {   # spacing m, mounting height m, delivered lumens, mount, CCT preference, max fixtures per feature
    'platform': (12., 4.5, 4500., 'pole', ('led_4000', 'fluorescent', 'led_3000'), 60),
    'parking': (30., 9., 14000., 'pole', None, 40),
    'yard': (60., 15., 32000., 'pole', ('hps', 'led_4000', 'metal_halide', 'led_5000'), 30),
    'fuel': (6., 5., 9000., 'wall', ('led_5000', 'metal_halide', 'led_4000'), 6),
    'pitch': (0., 18., 55000., 'pole', ('metal_halide', 'led_5000'), 4),
}


def _inside(poly, pts):
    from matplotlib.path import Path as MPath
    return MPath(poly).contains_points(pts)


def site_lighting(scene, hour, existing_xy):
    ways, src = _osm_ways(scene)
    o = scene['origin']; reg = region(o['latitude'], o['longitude']); name = scene.get('name', '')
    t = scene.get('terrain') or {}; W, E, S, N = t.get('west_m', -600), t.get('east_m', 600), t.get('south_m', -600), t.get('north_m', 600)
    blds = [np.asarray([p[:2] for p in b.get('footprint') or []], float) for b in scene.get('buildings') or []]
    from shapely.geometry import Point, Polygon
    from shapely.strtree import STRtree
    bpolys = [Polygon(b) for b in blds if len(b) >= 3]
    bpolys = [p if p.is_valid else p.buffer(0) for p in bpolys]
    tree = STRtree(bpolys) if bpolys else None
    taken = [tuple(p) for p in existing_xy]
    occ = np.asarray(taken, float) if taken else np.zeros((0, 2))
    fixtures, counts = [], {}

    def free(x, y, r=6.):
        nonlocal occ
        if not (W + 2 <= x <= E - 2 and S + 2 <= y <= N - 2):
            return False
        if occ.size and float(((occ - (x, y)) ** 2).sum(1).min()) < r * r:
            return False
        if tree is not None and len(tree.query(Point(x, y), predicate='intersects')):
            return False
        return True

    def add(kind, x, y, h, lm, mount, aim, key, pref):
        nonlocal occ
        if pref:
            ty = pref[int(_u(name, kind, key) * len(pref)) % len(pref)] if kind != 'yard' else _pick({p: w for p, w in zip(pref, (.4, .3, .15, .15))}, _u(name, 'yard', key))
        else:
            ty = lamp_type({}, reg, None, key, name)[0]
        fixtures.append(dict(id=f'night_v1_{kind}_{len(fixtures)}', position=[round(x, 3), round(y, 3), 0.], height_m=h, lumens=lm,
                             temperature_k=LAMP_TYPES[ty], lamp_type=ty, mount=mount, arm_direction_enu=[round(aim[0], 4), round(aim[1], 4)],
                             source=f'night_v1 site prior ({kind})'))
        occ = np.vstack([occ, [[x, y]]]); counts[kind] = counts.get(kind, 0) + 1

    for w in ways:
        kind = _site_kind(w['tags'])
        if kind is None:
            continue
        if kind == 'pitch' and not (17 <= hour < 22.5):
            continue
        spacing, h, lm, mount, pref, cap = SITE[kind]; pts = w['pts']; closed = len(pts) > 3 and np.allclose(pts[0], pts[-1])
        n_added = 0
        if kind == 'platform':
            if closed:   # area platform: lamps on the long axis of the oriented bounding box
                c = pts.mean(0); u, s_, vt = np.linalg.svd(pts - c); ax = vt[0]; proj = (pts - c) @ ax
                line = np.array([c + ax * proj.min(), c + ax * proj.max()])
            else:
                line = pts
            seg = np.diff(line, axis=0); L = np.hypot(seg[:, 0], seg[:, 1]); tot = L.sum()
            for k in range(int(tot // spacing) + 1):
                s = min(k * spacing + spacing / 2, tot); acc = 0.
                for j, l in enumerate(L):
                    if acc + l >= s and l > 0:
                        p = line[j] + seg[j] * (s - acc) / l; d = seg[j] / l
                        if free(p[0], p[1], 4.) and n_added < cap:
                            add(kind, p[0], p[1], h, lm, mount, (0., 0.), (w['id'], k), pref); n_added += 1
                        break
                    acc += l
            continue
        if not closed:
            continue
        c = pts.mean(0)
        area = .5 * abs(float(np.dot(pts[:, 0], np.roll(pts[:, 1], 1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], 1))))
        if kind == 'pitch':
            mn, mx = pts.min(0), pts.max(0)
            for k, (x, y) in enumerate([(mn[0], mn[1]), (mx[0], mn[1]), (mn[0], mx[1]), (mx[0], mx[1])]):
                if free(x, y, 4.):
                    v = c - (x, y); v = v / max(np.hypot(*v), 1e-6); add(kind, x, y, h, lm, mount, tuple(v), (w['id'], k), pref)
            continue
        if kind == 'fuel':
            for k, (dx, dy) in enumerate([(-3, -3), (3, -3), (-3, 3), (3, 3)]):
                if free(c[0] + dx, c[1] + dy, 2.):
                    add(kind, c[0] + dx, c[1] + dy, h, lm, mount, (0., 0.), (w['id'], k), pref)
            continue
        if kind == 'parking' and area < 400 or kind == 'yard' and area < 2500:
            continue
        if kind == 'parking' and (hour >= 23.5 or hour < 5) and _u(name, 'parking_off', w['id']) < .35:
            continue          # some retail / office lots switch off after closing
        mn, mx = pts.min(0), pts.max(0)
        xs = np.arange(mn[0] + spacing / 2, mx[0], spacing); ys = np.arange(mn[1] + spacing / 2, mx[1], spacing)
        if not len(xs) or not len(ys):
            xs, ys = np.array([c[0]]), np.array([c[1]])
        G = np.array([(x, y) for x in xs for y in ys]); G = G[_inside(pts, G)] if len(G) else G
        order = np.argsort([_u(name, kind, w['id'], i) for i in range(len(G))])
        for i in order[:cap]:
            x, y = G[i]
            if free(x, y, spacing * .4):
                add(kind, x, y, h, lm, mount, (0., 0.), (w['id'], i), pref)
    return fixtures, dict(source=src, counts=counts)


# ------------------------------------------------------------------------------------------------ camera program
CAMERA_NIGHT = {   # lens wide open (f-number) and highest usable video gain (ISO-equivalent) per camera model class
    'automotive_8mp': (1.8, 25600), 'cctv_1_2_8in': (1.4, 51200), 'dashcam_1_2_8in': (1.6, 25600), 'phone_main': (1.8, 12800),
    'action_cam': (2.8, 6400), 'drone_1in': (2.8, 12800), 'drone_4_3in': (2.8, 25600), 'drone_tele_1_2in': (4.4, 6400),
    'aerial_mapping_mf': (4., 6400), 'satellite_pushbroom_proxy': (4., 3200), 'virtual_36mm': (2., 51200)}
NIGHT_AE_BIAS_EV = -0.5       # video auto-exposure keeps night scenes a little darker than mid grey (dashcam / CCTV: -0.3 .. -1 EV)
RENDER_HEADROOM_EV = 2.       # night renders are exposed 2 EV brighter than the camera (8-bit shadow codes); the sensor stage scales back
NIGHT_BLOOM = .01             # dataset bloom intensity at night (UE default .675): closer to a real lens's veiling glare
CITY_UP_CD_PER_NW = 3e-3      # upward city luminance (cd/m2) per VIIRS nW cm-2 sr-1 (broadband DNB -> photopic, order of magnitude)


def sensor_for(agl_m, model='auto'):
    if model and model != 'auto':
        return model
    return 'automotive_8mp' if agl_m < 30 else 'drone_4_3in' if agl_m < 1200 else 'aerial_mapping_mf'


def illuminance(sky, glow_mcd, facts, cloud):
    """Horizontal illuminance terms (lux) for the exposure prior."""
    from weather_exposure_v2 import clear_sky, street_ramp
    h = sky['sun_altitude_deg']
    direct, diffuse = clear_sky(h) if h > -18 else (0., 0.)
    if h <= 0:
        direct, diffuse = 0., (diffuse if h > -18 else 0.)
    cloud_t = {'overcast': .3, 'stratus': .3, 'storm': .15, 'broken': .65}.get(cloud, 1.)
    malt = sky['moon_altitude_deg']
    moon = sky['moon_normal_lux'] * max(math.sin(malt * D2R), 0.) * math.exp(-.2 * (1 / max(math.sin(max(malt, 2.) * D2R), .05) - 1)) * 1.15 * cloud_t
    sky_nat = math.pi * NATURAL_SKY_MCD * 1e-3 * 1.32 * cloud_t
    sky_art = math.pi * glow_mcd * 1e-3 * 1.32
    lumens = float(facts.get('lamp_lumens') or 0.); area = max(float(facts.get('area_m2') or 1e6), 1e4)
    density = lumens / area
    lamps = (2. + 3.5 * min(density, 4.)) * street_ramp(h) if lumens > 0 or facts.get('buildings', 0) > 30 else 0.
    total = (direct + diffuse) * (cloud_t if h > 0 else 1.) + moon + sky_nat + sky_art + lamps
    return dict(sun_lux=round((direct + diffuse), 4), moon_lux=round(moon, 5), natural_sky_lux=round(sky_nat, 6), skyglow_lux=round(sky_art, 5),
                street_lamp_lux=round(lamps, 4), total_lux=round(total, 5))


def camera_program(E_total, facts, fps=30, model='automotive_8mp', bias_ev=NIGHT_AE_BIAS_EV):
    from weather_exposure_v2 import reflectance, camera_for
    rho = reflectance({}, facts); L = rho * E_total / math.pi
    ev = math.log2(max(L, 1e-9) * 100 / 12.5) - bias_ev        # positive bias in EV100 = darker frame
    n_open, iso_max = CAMERA_NIGHT.get(model, CAMERA_NIGHT['virtual_36mm'])
    tmax = min(1 / 30., 1. / max(fps, 1))
    if ev >= 9:              # daylight-ish: the weather v2 ladder
        cam = camera_for(ev, fps); cam.update(model=model, under_exposure_ev=0., key_luminance_cd_m2=round(L, 6)); return cam
    n = n_open; t = tmax
    iso = 100 * n * n / (t * 2 ** ev)
    if iso < 100:            # bright twilight: shorter shutter at base ISO
        iso = 100.; t = max(n * n / (2 ** ev * iso / 100), 1 / 8000)
    under = 0.
    if iso > iso_max:
        under = math.log2(iso / iso_max); iso = float(iso_max)
    iso = float(min(iso_max, max(100., round(iso / 10) * 10)))
    render_iso = float(min(iso * 2 ** RENDER_HEADROOM_EV, 102400.))
    return dict(exposure_s=round(t, 6), iso=iso, render_iso=render_iso, render_headroom_ev=round(math.log2(render_iso / iso), 3), aperture=n,
                ev100=round(math.log2(n * n / t * 100 / iso), 3), target_ev100=round(ev, 3),
                under_exposure_ev=round(under, 2), key_luminance_cd_m2=round(L, 7), reflectance=round(rho, 3), model=model,
                ae_bias_ev=bias_ev, shutter_limit_s=round(tmax, 6))


def ae_params(state):
    """Sensor-stage auto exposure for a night v1 run: (bias EV, ISO limit, camera model). Bias -1 EV at night, 0 above the
    horizon, smooth through civil twilight."""
    sun = state['celestial']['sun_altitude_deg']; u = min(max(-sun / 6., 0.), 1.); u = u * u * (3 - 2 * u)
    model = state['camera']['model']
    return NIGHT_AE_BIAS_EV * u, CAMERA_NIGHT.get(model, CAMERA_NIGHT['virtual_36mm'])[1], model


# ------------------------------------------------------------------------------------------------ resolve
def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, indent=1) + '\n').encode()
    if not path.is_file() or path.read_bytes() != data:
        path.write_bytes(data)
    return path


def resolve(scene_path, utc, cloud=None, fps=30, sensor='auto', agl_m=2., weather_state=None, stamp=None, scene=None):
    """Night v1 state for a run. weather_state: an existing weather v1/v2 state to augment (its v2 block gets the regional
    sky glow, its lamp sidecar the site lighting); else a stand-alone conditions file with a v2 block is written."""
    import weather_conditions_v1 as WX
    scene_path = Path(scene_path); scene = scene if scene is not None else json.loads(scene_path.read_text(encoding='utf-8'))
    o = scene['origin']; lat, lon = o['latitude'], o['longitude']
    when = datetime.datetime.fromisoformat(utc.replace('Z', '+00:00'))
    sky = celestial(lat, lon, when); sun = sky['sun_altitude_deg']
    hour, zone = civil_hour(lat, lon, when)
    facts = WX.scene_facts(scene); cloud = cloud or 'fair'
    glow = skyglow_or_prior(scene, cloud)
    stem = f"{scene_path.stem}_{hashlib.sha256(scene_path.read_bytes()).hexdigest()[:16]}"
    # lamp priors for the scene's own fixtures
    priors, pmeta = lamp_priors(scene)
    prior_path = _write(OUT / 'lamp_priors' / f'{stem}.json', dict(version=VERSION, scene=scene_path.name, region=pmeta['region'], counts=pmeta['counts'],
                        lamp_types=LAMP_TYPES, fixtures=priors, scope='Lamp type / CCT priors (OSM tags first, else macro-region x road-class mix, '
                        'coherent per 150 m cell). Not a municipal inventory; lumens unchanged.'))
    # supplement (weather v2 road-class lamps) + site lighting -> one sidecar
    from street_lighting_v2 import ensure as lamps_ensure
    sup_path, _ = lamps_ensure(scene_path); sup = json.loads(Path(sup_path).read_text())
    reg = pmeta['region']; supf = []
    for i, f in enumerate(sup.get('fixtures') or []):
        cls = f.get('road_class') or f.get('highway')
        t, src = lamp_type({}, reg, cls, (int(f['position'][0] // 150), int(f['position'][1] // 150), cls), scene.get('name', ''))
        g = dict(f); g['lamp_type'] = t; g['temperature_k'] = LAMP_TYPES[t]; supf.append(g)
    existing = [f['position'][:2] for f in (scene.get('street_lighting') or {}).get('fixtures') or []] + [f['position'][:2] for f in supf]
    site, smeta = site_lighting(scene, hour, existing)
    lamp_doc = dict(version=VERSION, scene=scene_path.name, supplement=Path(sup_path).name, supplement_fixtures=len(supf), site_fixtures=len(site),
                    site_counts=smeta['counts'], osm_source=smeta['source'], fixtures=supf + site,
                    scope='weather v2 road-class supplement (lamp types from night_v1 priors) + night_v1 site lighting priors (platforms, car parks, '
                          'yards, fuel canopies, lit pitches). Priors, not surveyed fixtures or photometry.')
    lamp_path = _write(OUT / 'lamps' / f'{stem}_h{int(hour) // 1:02d}.json', lamp_doc)
    # interior + AWB + sky glow (v2 block)
    lit = facts.get('street_lights', 0) > 0 or facts.get('buildings', 0) > 30
    wb, cct = WX.white_balance_k(sun, cloud, lit)
    v2 = dict(version='truthtracks_weather_v2', white_balance_k=wb, scene_illuminant_cct_k=cct,
              sky_glow_mcd_m2=round(glow['zenith_artificial_mcd_m2_cloud'], 4), sky_glow_azimuth_deg=glow['horizon_glow_azimuth_deg'],
              sky_glow_anisotropy=glow['horizon_glow_anisotropy'], lamp_demand=0., night_bloom_intensity=NIGHT_BLOOM,
              upward_city_luminance_cd_m2=round(CITY_UP_CD_PER_NW * float(glow.get('radiance_10km_nw', 0.)), 5), snow_depth_m=0., interior=WX.interior_shares(hour),
              scope='night_v1: camera AWB prior, regional VIIRS sky glow, lit-window shares by class and local civil clock.')
    E = illuminance(sky, glow['zenith_artificial_mcd_m2_cloud'], facts, cloud)
    model = sensor_for(agl_m, sensor)
    cam = camera_program(E['total_lux'], facts, fps, model)
    state = dict(version=VERSION, utc=utc, scene=scene_path.name, celestial=sky, time_class=time_class(sun), local_civil_hour=round(hour, 2),
                 civil_utc_offset_h=zone, region=reg, cloud=cloud, skyglow=glow, illuminance=E, camera=cam,
                 lamp_priors=dict(file=prior_path.relative_to(ROOT).as_posix(), sha256=_sha(prior_path), counts=pmeta['counts']),
                 lamps=dict(file=lamp_path.relative_to(ROOT).as_posix(), sha256=_sha(lamp_path), supplement=len(supf), site=smeta['counts']))
    if weather_state:          # augment the weather scenario
        ws = weather_state
        if ws.get('v2') is not None:
            ws['v2'].update(sky_glow_mcd_m2=v2['sky_glow_mcd_m2'], sky_glow_azimuth_deg=v2['sky_glow_azimuth_deg'], sky_glow_anisotropy=v2['sky_glow_anisotropy'],
                            night_bloom_intensity=v2['night_bloom_intensity'], upward_city_luminance_cd_m2=v2['upward_city_luminance_cd_m2'],
                            interior=v2['interior'])
        else:
            ws['v2'] = v2
        ws['street_lighting_v2'] = dict(file=state['lamps']['file'], sha256=state['lamps']['sha256'])
        ws['night_v1'] = state
        Path(ws['conditions_file']).write_text(json.dumps(ws, indent=1) + '\n', encoding='utf-8')
        return ws, state
    cond = ROOT / 'Saved/Diagnostics' / f'night_conditions_{stamp or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%f")}.json'
    ws = dict(version='truthtracks_weather_conditions_v1', weather='none', time_of_day='keep', utc=utc, native={}, surface={},
              labels=dict(time_class=state['time_class'], sun_altitude_deg=sun, local_solar_hour=round((when.hour + when.minute / 60 + lon / 15) % 24, 2),
                          precipitation='none', precipitation_intensity=0., ground='dry', snow_cover=0., fog='none', visibility_m=None, cloud=cloud, night=sun < -4),
              scene_facts=facts, v2=v2, native_seed=int(_u(scene.get('name', ''), utc) * 2 ** 31), conditions_file=cond.as_posix(),
              street_lighting_v2=dict(file=state['lamps']['file'], sha256=state['lamps']['sha256']), camera_awb={}, night_v1=state)
    cond.parent.mkdir(parents=True, exist_ok=True); cond.write_text(json.dumps(ws, indent=1) + '\n', encoding='utf-8')
    return ws, state


def native_args(state):
    """Extra native flags of night v1 (the weather flags come from weather_conditions_v1.native_args)."""
    n = state.get('night_v1') or {}
    out = []
    if n.get('lamp_priors'):
        out += ['-TTNightLampPriors=' + (ROOT / n['lamp_priors']['file']).as_posix(), '-TTNightLampPriorsSha=' + n['lamp_priors']['sha256']]
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['show', 'skyglow', 'celestial'])
    ap.add_argument('args', nargs='+'); ap.add_argument('--cloud', default='fair'); ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--sensor', default='auto'); ap.add_argument('--agl', type=float, default=2.)
    a = ap.parse_args()
    if a.mode == 'skyglow':
        g = skyglow(float(a.args[0]), float(a.args[1])); g.pop('provenance', None); print(json.dumps(g, indent=1))
    elif a.mode == 'celestial':
        print(json.dumps(celestial(float(a.args[0]), float(a.args[1]), datetime.datetime.fromisoformat(a.args[2].replace('Z', '+00:00'))), indent=1))
    else:
        ws, st = resolve(a.args[0], a.args[1], a.cloud, a.fps, a.sensor, a.agl, stamp='show')
        st['skyglow'].pop('provenance', None); print(json.dumps(st, indent=1))
