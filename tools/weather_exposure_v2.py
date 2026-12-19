"""MIT. Weather v2 exposure: physically based scene-key model, renderer calibration, metering and exposure lock.

    weather_exposure_v2.py fit [reports/weather/*.json ...]   refit data/weather_v2/exposure_calibration.json from metered runs
    weather_exposure_v2.py show <conditions.json>             print the model terms for a conditions file

Model (no location constants; inputs are the weather_conditions_v1 labels + scene facts):
  horizontal illuminance E = direct sun (Kasten-Young air mass, clear-sky extinction) x cloud transmission
                           + diffuse sky / twilight (log-quadratic twilight fit through ~700 lx at sunset, 3.4 lx at -6 deg,
                             0.008 lx at -12 deg, starlight floor) x cloud factor x precipitation / fog factors
                           + artificial street lighting (lamp lumen density x utilisation x the street-light ramp);
  scene key luminance L = rho_eff x E / pi with rho_eff = 0.15 urban / 0.12 natural, raised by snow cover;
  EV100_physical = log2(L x 100 / 12.5)   (reflected-light meter constant K = 12.5);
  EV100 = EV100_physical + c(sun altitude): c is a piecewise-linear renderer calibration (knots in sun altitude) fitted by
          ridge-regularised least squares to metered runs (data/weather_v2/exposure_calibration.json, points listed there).
Metering: UE's default filmic tonemapper is matched by the ACES fitted curve (Narkowicz) + sRGB OETF (checked on the s1
exposure pairs: rms 0.04 EV in mid-tones). A frame's central median m is mapped back to relative scene exposure
x = T^-1(m), so a frame is off by log2(x(m) / x(key)) EV. Clips: one-frame pre-pass at the model exposure, at most two
corrections, then the clip runs with the exposure LOCKED (no per-frame adaptation, deterministic).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / 'data/weather_v2/exposure_calibration.json'
KNOTS = [-30., -12., -6., -2., 2., 8., 20., 60.]


# ---------------------------------------------------------------------------------------------------------------------
# tonemapper response (display value of the frame median <-> relative scene exposure)
def _srgb(l):
    l = np.clip(l, 0, 1); return np.where(l <= .0031308, 12.92 * l, 1.055 * np.power(l, 1 / 2.4) - .055)


def display(x):
    x = np.asarray(x, dtype=np.float64)
    return _srgb(np.clip((x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14), 0, 1))


_X = np.exp(np.linspace(np.log(1e-6), np.log(60.), 4000)); _M = display(_X)


def scene_from_display(m):
    """Inverse tone curve (monotone table); m in 0..1 display value."""
    return float(np.exp(np.interp(min(max(m, float(_M[0])), float(_M[-1]) - 1e-6), _M, np.log(_X))))


def correction_ev(median, key):
    """EV to ADD to EV100 so the median lands on the key (positive = frame too bright -> darker exposure)."""
    return math.log2(scene_from_display(max(median, 1e-4)) / scene_from_display(key))


def camera_ev100(exposure_s, iso, aperture):
    return math.log2(aperture * aperture / exposure_s * 100. / iso)


def frame_median(png):
    from PIL import Image
    a = np.asarray(Image.open(png).convert('L'), dtype=np.float64) / 255.; h, w = a.shape
    return float(np.median(a[h // 10:h - h // 10, w // 10:w - w // 10]))


# ---------------------------------------------------------------------------------------------------------------------
# physical scene key
CLOUD_DIRECT = {'clear': 1., 'cirrus': .8, 'fair': .9, 'cumulus': .8, 'broken': .55, 'stratus': 0., 'overcast': 0., 'storm': 0.}
CLOUD_DIFFUSE = {'clear': 1., 'cirrus': 1.1, 'fair': 1.1, 'cumulus': 1.2, 'broken': 1.3}
CLOUD_GLOBAL = {'stratus': .32, 'overcast': .28, 'storm': .12}          # fraction of the clear-sky global illuminance
CLOUD_TWILIGHT = {'broken': .8, 'stratus': .45, 'overcast': .4, 'storm': .25}


def twilight_lux(h):
    return max(10 ** (2.85 + .3233 * h - .00639 * h * h), 1e-3)


def clear_sky(h):
    """(direct horizontal, diffuse horizontal) lux, clear sky, sun altitude h deg."""
    if h <= 0:
        return 0., twilight_lux(h)
    s = math.sin(math.radians(h)); m = 1. / (s + .50572 * (h + 6.07995) ** -1.6364)
    return 127500. * math.exp(-.21 * m) * s, twilight_lux(0.) + 15500. * s ** .8


def street_ramp(h):
    f = min(max(-h / 6., 0.), 1.); return f * f * (3 - 2 * f)


def illuminance(labels, facts):
    h = float(labels.get('sun_altitude_deg') or 0.); cloud = labels.get('cloud') or 'clear'
    direct, diffuse = clear_sky(h)
    if h > 0:
        if cloud in CLOUD_GLOBAL:
            direct, diffuse = 0., (direct + diffuse) * CLOUD_GLOBAL[cloud]
        else:
            direct *= CLOUD_DIRECT.get(cloud, .9); diffuse *= CLOUD_DIFFUSE.get(cloud, 1.)
    else:
        diffuse *= CLOUD_TWILIGHT.get(cloud, 1.)
    wx = 1.
    if labels.get('precipitation') not in (None, 'none'):
        wx *= 1. - .35 * float(labels.get('precipitation_intensity') or 0.)
    vis = labels.get('visibility_m')
    if vis and vis < 1500:
        wx *= .75 + .25 * vis / 1500.
    lumens = float(facts.get('lamp_lumens') or 0.); area = max(float(facts.get('area_m2') or 1e6), 1e4)
    lit = facts.get('street_lights', 0) > 0 or facts.get('buildings', 0) > 30
    density = lumens / area if lumens else (.3 if lit else 0.)
    artificial = (2. + 3.5 * min(density, 4.)) * street_ramp(h) if lit else 0.
    return dict(direct_lux=direct * wx, diffuse_lux=diffuse * wx, artificial_lux=artificial, total_lux=(direct + diffuse) * wx + artificial + 1e-3)


def reflectance(labels, facts):
    built = float(facts.get('built_fraction') or (.2 if facts.get('buildings', 0) > 30 else .03))
    rho = .12 + .03 * min(built / .2, 1.)
    snow = float(labels.get('snow_cover') or 0.)
    return rho + (.75 - rho) * .55 * snow


def physical_ev100(labels, facts):
    e = illuminance(labels, facts); rho = reflectance(labels, facts)
    lum = rho * e['total_lux'] / math.pi
    return math.log2(lum * 100. / 12.5), dict(e, reflectance=round(rho, 3), key_luminance_cd_m2=lum)


OVERCAST = ('overcast', 'stratus', 'storm')


def load_calibration():
    if CAL.exists():
        d = json.loads(CAL.read_text()); return d['knots_sun_altitude_deg'], d['offset_ev'], d.get('overcast_offset_ev', 0.)
    return KNOTS, [0.] * len(KNOTS), 0.


def offset(h, cloud=None, cal=None):
    knots, values, over = cal or load_calibration()
    return float(np.interp(h, knots, values)) + (over if cloud in OVERCAST and h > -6 else 0.)


def model_ev100(labels, facts, cal=None):
    ev, terms = physical_ev100(labels, facts)
    c = offset(float(labels.get('sun_altitude_deg') or 0.), labels.get('cloud'), cal)
    terms.update(ev100_physical=round(ev, 3), calibration_offset_ev=round(c, 3))
    return round(ev + c, 2), terms


# ---------------------------------------------------------------------------------------------------------------------
def camera_for(ev100, fps=30):
    """Preference order: base ISO and f/8 by day; open the aperture before raising ISO above 1600 (dusk / night)."""
    tmax = min(1 / 30, .8 / max(fps, 1))
    ladder = [(8., i) for i in (50, 100, 200, 400)] + [(5.6, i) for i in (400, 800)] + [(4., i) for i in (800, 1600)] + \
             [(2.8, i) for i in (1600, 3200, 6400, 12800, 25600)] + [(2., 25600), (1.4, 25600), (1.4, 51200), (1.4, 102400)]
    for n, iso in ladder:
        t = n * n / (2 ** ev100 * iso / 100)
        if 1 / 8000 <= t <= tmax:
            return dict(exposure_s=round(t, 6), iso=iso, aperture=n, ev100=round(ev100, 2))
    n, iso = (8., 50) if ev100 > 10 else (1.4, 102400)
    t = min(max(n * n / (2 ** ev100 * iso / 100), 1 / 8000), tmax)
    return dict(exposure_s=round(t, 6), iso=iso, aperture=n, ev100=round(camera_ev100(t, iso, n), 2))


def meter(render, ev0, key, tol=.3, passes=3):
    """render(camera) -> (median or None, info). Returns (camera, history). Secant in log exposure, monotone response."""
    ev = ev0; history = []
    for _ in range(passes):
        cam = camera_for(ev); med, info = render(cam)
        if med is None:
            history.append(dict(camera=cam, error=info)); break
        used = camera_ev100(cam['exposure_s'], cam['iso'], cam['aperture'])
        corr = correction_ev(med, key); history.append(dict(camera=cam, ev100_used=round(used, 3), median=round(med, 4), correction_ev=round(corr, 3), info=info))
        if abs(corr) <= tol:
            return cam, history
        ev = used + max(-5., min(5., corr))
    return camera_for(ev), history


# camera auto white balance (twilight): partial grey world on linearised channel medians of the central frame
AWB_KEEP = .35            # share of the illuminant cast a camera AWB keeps (sunset warmth / blue hour)
AWB_SLOPE = .008          # d ln(R/B) / d mired of UE's white balance in linear light (measured on s1 vs weather2 dusk frames)


def chroma(png):
    from PIL import Image
    a = np.asarray(Image.open(png).convert('RGB'), dtype=np.float64) / 255.; h, w, _ = a.shape
    c = a[h // 10:h - h // 10, w // 10:w - w // 10].reshape(-1, 3)
    lin = [scene_from_display(max(float(np.mean(c[:, k])), 1e-3)) for k in range(3)]
    return math.log(lin[0] / lin[2]), math.log(lin[1] / math.sqrt(lin[0] * lin[2]))


def awb_step(ln_rb, wb_k):
    """Next white balance (K) so that only AWB_KEEP of the cast (estimated at the neutral 6500 K setting) remains."""
    mired = 1e6 / wb_k; cast = ln_rb + AWB_SLOPE * (mired - 1e6 / 6500.)
    target = AWB_KEEP * cast; new = mired + (ln_rb - target) / AWB_SLOPE
    return min(max(1e6 / max(new, 60.), 2500.), 12000.), cast


AWB_TINT_SLOPE = -1.0     # d ln(G / sqrt(RB)) / d WhiteTint (UE isotherm offset, Bradford adaptation of a grey: negative tint = greener)


def awb_tint(ln_g, tint):
    """Next WhiteTint so that only AWB_KEEP of the green / magenta cast remains (ln_g = cast + AWB_TINT_SLOPE x tint)."""
    cast = ln_g - AWB_TINT_SLOPE * tint
    return round(min(max((AWB_KEEP - 1) * cast / AWB_TINT_SLOPE, -.5), .5), 3), cast


# ---------------------------------------------------------------------------------------------------------------------
def fit(points, ridge=.35):
    """points: (sun_alt, cloud, ev_metered - ev_physical). Piecewise-linear offset at KNOTS (first-difference ridge: knots
    without data stay level with their neighbours, no extrapolated trend) + one offset for overcast skies by day."""
    n = len(KNOTS); rows = []; rhs = []
    if not points:
        return [0.] * n, 0.
    for h, cloud, r in points:
        w = np.zeros(n + 1); h = min(max(h, KNOTS[0]), KNOTS[-1]); j = max(i for i in range(n - 1) if KNOTS[i] <= h) if h < KNOTS[-1] else n - 2
        t = (h - KNOTS[j]) / (KNOTS[j + 1] - KNOTS[j]); w[j] = 1 - t; w[j + 1] = t; w[n] = 1. if cloud in OVERCAST and h > -6 else 0.
        rows.append(w); rhs.append(r)
    for i in range(n - 1):
        w = np.zeros(n + 1); w[i], w[i + 1] = -ridge, ridge; rows.append(w); rhs.append(0.)
    for i in range(n + 1):
        w = np.zeros(n + 1); w[i] = .02 if i < n else .3; rows.append(w); rhs.append(0.)
    sol, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(rhs), rcond=None)
    return [round(float(v), 3) for v in sol[:n]], round(float(sol[n]), 3)


def metered_points(reports):
    """Collect (case, sun altitude, ev100 used, median, key, labels, facts) from weather sheet summaries + run reports."""
    out = []
    for rep in reports:
        d = json.loads(Path(rep).read_text())
        for r in d.get('results', []):
            passes = r.get('metering') or []; v1 = not passes
            if not passes and r.get('camera_settings'):   # v1 summaries: first pass + final
                for p in ([r['first_pass']] if r.get('first_pass') else []) + [r]:
                    s = p.get('camera_settings') or {}
                    if p.get('run') and s.get('ExposureS'):
                        png = Path(p['run']) / 'images/rgb/000000.png'
                        if png.exists():
                            passes.append(dict(ev100_used=camera_ev100(float(s['ExposureS']), float(s['ISO']), float(s['Aperture'])), median=frame_median(png)))
            cond = r.get('conditions_file'); key = r.get('key')
            if not cond and r.get('report') and (ROOT / r['report']).exists():
                cond = (json.loads((ROOT / r['report']).read_text()).get('weather_conditions') or {}).get('conditions_file')
            if key is None:   # v1 summaries: the case key lives in tools/weather_sheet_v1.py
                sys.path.insert(0, str(ROOT / 'tools')); import weather_sheet_v1; key = weather_sheet_v1.CASES.get(r['name'], {}).get('key', .4)
            for p in passes:
                if p.get('median') is None or p['median'] < .02 or p['median'] > .97 or (v1 and (r.get('labels') or {}).get('night')):
                    continue   # v1 night frames predate the v2 night lighting
                out.append(dict(source=Path(rep).name, case=r['name'], ev100_used=p['ev100_used'], median=p['median'], key=key, conditions=cond))
    return out


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ('fit', 'show'):
        print(__doc__); return
    if a[0] == 'show':
        st = json.loads(Path(a[1]).read_text()); ev, terms = model_ev100(st['labels'], st['scene_facts']); print(json.dumps(dict(ev100=ev, **terms), indent=1)); return
    reports = a[1:] or [str(ROOT / 'reports/weather/s1.json')] + sorted(str(p) for p in (ROOT / 'reports/weather').glob('weather2*.json'))
    pts = []; rows = []
    for p in metered_points(reports):
        cf = p.get('conditions')
        if not cf or not Path(cf).exists():
            continue
        st = json.loads(Path(cf).read_text()); phys, _ = physical_ev100(st['labels'], st['scene_facts'])
        target = p['ev100_used'] + correction_ev(p['median'], p['key']); h = float(st['labels']['sun_altitude_deg']); cloud = st['labels'].get('cloud')
        v1 = (st.get('exposure_model') or {}).get('ev100_v1_prior', (st.get('exposure') or {}).get('ev100'))
        pts.append((h, cloud, target - phys))
        rows.append(dict(case=p['case'], source=p['source'], sun_altitude_deg=h, cloud=cloud, ev100_metered=round(target, 3), ev100_physical=round(phys, 3),
                         v1_prior_error_ev=round(v1 - target, 3) if v1 is not None else None))
    before = load_calibration(); values, over = fit(pts)
    for r in rows:
        r['residual_before_ev'] = round(r['ev100_physical'] + offset(r['sun_altitude_deg'], r['cloud'], before) - r['ev100_metered'], 3)
        r['model_error_ev'] = round(r['ev100_physical'] + offset(r['sun_altitude_deg'], r['cloud'], (KNOTS, values, over)) - r['ev100_metered'], 3)
    CAL.parent.mkdir(parents=True, exist_ok=True)
    rms = lambda k: round(math.sqrt(sum(r[k] ** 2 for r in rows if r[k] is not None) / max(sum(r[k] is not None for r in rows), 1)), 3)
    summary = dict(n=len(rows), rms_v1_prior_ev=rms('v1_prior_error_ev'), rms_before_ev=rms('residual_before_ev'), rms_model_ev=rms('model_error_ev'),
                   max_abs_model_ev=max((abs(r['model_error_ev']) for r in rows), default=None))
    CAL.write_text(json.dumps(dict(version='truthtracks_weather_exposure_v2', knots_sun_altitude_deg=KNOTS, offset_ev=values, overcast_offset_ev=over,
                                   summary=summary, points=rows, sign='error = predicted EV100 - metered EV100 (positive = frame would be too dark)',
                                   method='ridge least squares, piecewise linear in sun altitude + overcast offset, on ev100_metered - ev100_physical'), indent=1) + '\n')
    print(json.dumps(dict(offset_ev=values, overcast_offset_ev=over, **summary), indent=1))


if __name__ == '__main__':
    main()
