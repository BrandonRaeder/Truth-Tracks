"""MIT. Rice paddy state v1: flooded / green / ripe / harvested per paddy field, for the GroundClassV3 water film.

Run on derived scenes after step 3 (crop scatter):  prepare_paddy_state_v1.py data/scenes/<name>_classes_v3.json [...]
Optional what-if: --month M (1-12) overrides the scene month (recorded as month_source 'override'); --output writes a
copy instead of updating the scene in place (never the parent scene).

Inputs (all already in the derived scene; nothing per place):
  - ground_materials.surface_classes_v3: special class (weights file 3, A) with landuse.special_use == 'paddy'
    (OSM landuse=paddy / crop=rice), aux G field ids, biome_detail.koppen, landuse.seasonal_state (scene month, hemisphere)
  - terrain imagery (+ acquisition date) and the Sentinel scene-classification water label when present,
    vegetation_evidence red/NIR when ready; terrain DEM (slope -> terraces)
Decision: a climate rice calendar (Koppen + latitude + hemisphere) gives the expected state at the scene month, with a
per-field asynchrony (+-0.75 month; equatorial Af: the whole cycle). Imagery evidence inside each field (water-like,
green, yellow-gold, brown/bare, relative to the scene's own vegetation / bare references) is weighted by how close the
imagery date is to the scene month (same month 1, one month 0.5, >= 2 months 0) and blended with the calendar.
Writes ground_materials.surface_classes_v3.paddy_v1 and a hash-named RGBA8 mask on the class grid:
  R = per-field visible-water fraction (0 = drained / not paddy), G = distance to the field edge / 8 m (bunds),
  B = share of drained plots inside large fields (asynchronous farmers), A = terrace strength (DEM slope 2-6 deg).
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import surface_classes as sc  # noqa: E402

RASTER_DIR = ROOT / 'data/rasters/surface_classes_v3'
STATES = ('flooded', 'green', 'ripe', 'harvested')
WET = ('flooded', 'green')
ASYNC_MONTHS = 0.75        # spread of transplanting dates between fields/farmers
EDGE_SCALE_M = 8.0         # mask G encodes 0..8 m to the field edge
# Climate rice calendars, northern-hemisphere months (southern: +6). (state, visible water fraction between plants).
# Sources: IRRI / FAO crop calendars (wet-season monsoon crop transplanted at monsoon onset, irrigated dry-season crop
# in winter/spring; single summer crop in temperate and arid irrigated regions). Region-generic, not per place.
CALENDARS = {
    'monsoon_double': {1: ('flooded', .85), 2: ('green', .6), 3: ('green', .35), 4: ('green', .2), 5: ('ripe', 0), 6: ('harvested', 0),
                       7: ('flooded', .85), 8: ('green', .55), 9: ('green', .3), 10: ('ripe', 0), 11: ('harvested', 0), 12: ('harvested', 0)},
    'single_summer': {1: ('harvested', 0), 2: ('harvested', 0), 3: ('harvested', 0), 4: ('harvested', 0), 5: ('flooded', .85), 6: ('green', .55),
                      7: ('green', .3), 8: ('green', .15), 9: ('ripe', 0), 10: ('harvested', 0), 11: ('harvested', 0), 12: ('harvested', 0)},
}
# Equatorial (Af): continuous asynchronous cropping -> share of the ~4-month cycle in each state.
EQUATORIAL = {'flooded': (.2, .85), 'green': (.45, .4), 'ripe': (.15, 0), 'harvested': (.2, 0)}
# Typical plot size of unmapped subdivisions (bund spacing) when OSM maps a whole paddy block as one polygon.
PLOT_M = {'monsoon_double': 32.0, 'equatorial': 32.0, 'single_summer': 80.0}


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def write_png(array, kind):
    RASTER_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO(); Image.fromarray(np.ascontiguousarray(array), 'RGBA').save(buf, format='PNG', compress_level=6)
    data = buf.getvalue(); digest = sha256_bytes(data)
    path = RASTER_DIR / ('%s_%s.png' % (kind, digest[:16]))
    if path.exists() and path.read_bytes() != data:
        raise ValueError('hash-named raster collision: %s' % path)
    if not path.exists():
        path.write_bytes(data)
    return {'file': rel(path), 'sha256': digest, 'width': int(array.shape[1]), 'height': int(array.shape[0])}


def raster(spec):
    data = (ROOT / spec['file']).read_bytes()
    if spec.get('sha256') and sha256_bytes(data) != spec['sha256']:
        raise ValueError('hash mismatch: ' + spec['file'])
    return np.asarray(Image.open(io.BytesIO(data)).convert('RGBA'))


def srgb_to_linear(c):
    c = np.asarray(c, np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def cropping_system(koppen, latitude):
    k = (koppen or '').strip()
    if k.startswith('Af'):
        return 'equatorial', 'Koppen Af: continuous asynchronous rice cropping'
    if k[:1] == 'A' or k[:2] == 'Cw' or (k[:3] == 'Cfa' and abs(latitude) <= 30):
        return 'monsoon_double', 'monsoon climate (Koppen %s, lat %.1f): wet-season crop at monsoon onset + irrigated dry-season crop' % (k, latitude)
    return 'single_summer', 'Koppen %s, lat %.1f: one summer rice crop (flooded at transplanting, drained before harvest)' % (k or '?', latitude)


def calendar_state(system, month):
    """(state, water) at a fractional NH-equivalent month (1..12.99)."""
    m = int(math.floor(month - 1)) % 12 + 1
    return CALENDARS[system][m]


def prior(system, month, offsets):
    """Probability of each state over field phase offsets; plus mean water fraction for wet states."""
    if system == 'equatorial':
        return {s: EQUATORIAL[s][0] for s in STATES}, {s: EQUATORIAL[s][1] for s in STATES}
    p = {s: 0.0 for s in STATES}; wsum = {s: 0.0 for s in STATES}
    for o in offsets:
        s, w = calendar_state(system, month + o); p[s] += 1; wsum[s] += w
    water = {s: (wsum[s] / p[s] if p[s] else CALENDARS[system][1][1] * 0) for s in STATES}
    return {s: p[s] / len(offsets) for s in STATES}, water


def field_hash(fid):
    return int(hashlib.sha256(str(int(fid)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def imagery_month(scene):
    src = (scene.get('terrain') or {}).get('imagery_source') or {}
    best, px = None, -1
    for s in src.get('sources') or []:
        t = s.get('acquisition_datetime') or s.get('catalog_datetime')
        if t and (s.get('contributed_pixels') or 0) > px:
            try:
                best = dt.datetime.fromisoformat(t.replace('Z', '+00:00')); px = s.get('contributed_pixels') or 0
            except ValueError:
                pass
    return best


def month_weight(a, b):
    d = abs(a - b) % 12; d = min(d, 12 - d)
    return max(0.0, 1.0 - d / 2.0)


def classify_pixels(rgb, land, scl=None, red=None, nir=None):
    """Per-pixel water / green / ripe / bare (bool arrays) from display RGB, relative to the scene's own references."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    s = np.maximum(r + g + b, 1.0); lum = s / 3.0
    exg = (2 * g - r - b) / s
    ref_lum = float(np.median(lum[land])) if land.any() else 80.0
    veg_ref = float(np.percentile(exg[land], 90)) if land.any() else 0.2
    bare_ref = float(np.percentile(exg[land], 10)) if land.any() else 0.0
    gi = (exg - bare_ref) / max(veg_ref - bare_ref, 0.03)
    mx = np.max(rgb, -1); mn = np.min(rgb, -1); sat = (mx - mn) / np.maximum(mx, 1.0)
    hue = np.zeros(lum.shape)
    nz = mx > mn
    hue[nz] = np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b))[nz] % 360  # 0 red, 60 yellow, 120 green
    water = (lum < 0.8 * ref_lum) & (gi < 0.45) & ((b / s >= 0.31) | (sat < 0.16))
    if scl is not None:
        water |= scl == 6  # Sentinel-2 SCL water
    if red is not None and nir is not None:
        ndvi = (nir - red) / np.maximum(nir + red, 1e-6)
        water = (water & (ndvi < 0.3)) | ((ndvi < 0.05) & (lum < ref_lum))
    green = ~water & (gi >= 0.55)
    ripe = ~water & ~green & (hue >= 28) & (hue <= 62) & (sat >= 0.28) & (lum >= 0.9 * ref_lum)
    bare = ~water & ~green & ~ripe
    return dict(water=water, green=green, ripe=ripe, bare=bare), dict(ref_lum=round(ref_lum, 1), veg_exg=round(veg_ref, 3), bare_exg=round(bare_ref, 3))


def load_scl(scene, grid):
    src = (scene.get('terrain') or {}).get('imagery_source') or {}
    meta = src.get('scene_classification') or {}
    ext = scene['terrain'].get('imagery_extent_m')
    if not meta.get('file') or not ext or not (ROOT / meta['file']).exists():
        return None
    arr = np.asarray(Image.open(ROOT / meta['file']))
    return sc.sample_categorical(arr, ext, grid) if arr.ndim == 2 else None


def load_nir(scene, grid):
    ve = scene.get('vegetation_evidence') or {}
    if ve.get('status') != 'ready' or not ve.get('file') or not (ROOT / ve['file']).exists():
        return None, None
    payload = (ROOT / ve['file']).read_bytes()
    if ve.get('sha256') and sha256_bytes(payload) != ve['sha256']:
        return None, None
    ext = ve.get('extent_m') or scene['terrain'].get('imagery_extent_m')
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        red = sc.resample_to_grid(np.asarray(z['red'], np.float32), ext, grid, order=1, reduce=False)
        nir = sc.resample_to_grid(np.asarray(z['nir'], np.float32), ext, grid, order=1, reduce=False)
    return red, nir


def decide(scene_path, month_override=None, output=None):
    scene_path = Path(scene_path)
    scene = json.loads(scene_path.read_text(encoding='utf-8'))
    key = scene['ground_materials']['surface_classes_v3']
    lu = key.get('landuse') or {}
    if lu.get('special_use') != 'paddy':
        removed = key.pop('paddy_v1', None) is not None
        if removed:
            scene_path.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
        return {'scene': scene_path.name, 'paddy': False, 'removed_stale_key': removed}
    ext = key['extent_m']
    grid = {'width': key['grid']['width'], 'height': key['grid']['height'], 'extent_m': dict(ext),
            'spacing_m': [(ext['east_m'] - ext['west_m']) / key['grid']['width'], (ext['north_m'] - ext['south_m']) / key['grid']['height']]}
    H, W = grid['height'], grid['width']; px_area = grid['spacing_m'][0] * grid['spacing_m'][1]
    weights = [raster(w) for w in key['weights']]
    total = sum(w.astype(np.float32).sum(-1) for w in weights)
    land = total > 128
    special = weights[3][..., 3].astype(np.float32) / 255.0
    paddy = special > 0.5
    aux = raster(key['aux'])
    fid = aux[..., 1].astype(np.int32)

    # fields: connected paddy components split by the binder's per-field ids
    comp, ncomp = ndimage.label(paddy)
    combo = np.where(paddy, comp * 256 + fid, 0)
    uniq, inv = np.unique(combo, return_inverse=True); fields = inv.reshape(combo.shape)  # 0 = not paddy
    nfields = len(uniq) - 1

    # bunds: distance to the field edge (non-paddy pixels and field-id changes)
    edge = ~paddy.copy()
    for ax in (0, 1):
        d = np.diff(fields, axis=ax) != 0
        if ax == 0:
            edge[1:] |= d; edge[:-1] |= d
        else:
            edge[:, 1:] |= d; edge[:, :-1] |= d
    edge_m = ndimage.distance_transform_edt(~edge, sampling=(grid['spacing_m'][1], grid['spacing_m'][0]))

    # terraces from the DEM
    t = scene['terrain']
    slope, _ = sc.slope_and_elevation(np.asarray(t['heights_m'], float).reshape(t['height'], t['width']), t, grid)
    ps = slope[paddy]
    slope_p50 = float(np.median(ps)) if ps.size else 0.0
    terraces = bool(slope_p50 >= 3.0)
    terrace_strength = np.clip((slope - 2.0) / 4.0, 0, 1) * paddy
    step_m = float(np.clip(math.tan(math.radians(max(slope_p50, 0.5))) * 10.0, 0.5, 3.0)) if terraces else 0.0

    # climate calendar
    seas = lu.get('seasonal_state') or {}
    lat = float(scene['origin']['latitude'])
    koppen = (key.get('biome_detail') or {}).get('koppen')
    system, system_rule = cropping_system(koppen, lat)
    month = int(month_override or seas.get('scene_month') or dt.datetime.now(dt.timezone.utc).month)
    month_source = 'override' if month_override else seas.get('month_source', 'now')
    nh_month = month if lat >= 0 else (month + 5) % 12 + 1
    offsets = np.linspace(-ASYNC_MONTHS, ASYNC_MONTHS, 31) + 0.5  # mid-month
    p_scene, water_scene = prior(system, nh_month, offsets)

    # imagery evidence
    img_file = t.get('imagery_file'); rgb = None; img_info = {}
    if img_file and (ROOT / img_file).exists():
        iext = t.get('imagery_extent_m') or {k: t[k] for k in ('west_m', 'east_m', 'south_m', 'north_m')}
        rgb = np.clip(sc.resample_to_grid(np.asarray(Image.open(ROOT / img_file).convert('RGB'), np.float32), iext, grid, order=1, reduce=False), 0, 255)
    when = imagery_month(scene)
    w_img = 0.0
    if rgb is not None and when is not None:
        img_nh = when.month if lat >= 0 else (when.month + 5) % 12 + 1
        w_img = month_weight(img_nh, nh_month)
        img_info = {'file': img_file, 'acquired': when.date().isoformat(), 'month_weight': w_img,
                    'provider': (t.get('imagery_source') or {}).get('provider'), 'gsd_m': (t.get('imagery_source') or {}).get('native_resolution_m')}
    cls = None
    if rgb is not None:
        red, nir = load_nir(scene, grid)
        cls, refs = classify_pixels(rgb, land, load_scl(scene, grid), red, nir)
        img_info.update(refs=refs, nir=red is not None)

    # water colour: water-like pixels inside paddy, else scene water bodies (no land), else the paddy colour; turbid albedo ~0.05
    def lin_median(mask):
        return srgb_to_linear(np.median(rgb[mask], 0)) if rgb is not None and mask.sum() >= 20 else None
    paddy_lin = lin_median(paddy)
    water_lin = lin_median(paddy & cls['water']) if cls is not None else None
    water_src = 'paddy water-like pixels'
    if water_lin is None:
        water_lin = lin_median(~land & (cls['water'] if cls is not None else ~land)); water_src = 'scene water bodies'
    if water_lin is None:
        water_lin = paddy_lin; water_src = 'paddy colour'
    if water_lin is None:
        water_lin = np.array([.05, .045, .035]); water_src = 'default turbid'
    chroma = water_lin / max(float(water_lin.mean()), 1e-4)
    if paddy_lin is not None:
        chroma = 0.6 * chroma + 0.4 * paddy_lin / max(float(paddy_lin.mean()), 1e-4)
    chroma = 0.5 + 0.5 * np.clip(chroma, 0.7, 1.35); chroma /= chroma.mean()  # turbid shallow water: half the sediment hue
    water_rgb = [round(float(v), 4) for v in chroma * 0.05]

    # per-field decision
    R = np.zeros((H, W), np.float32); B = np.zeros((H, W), np.float32)
    field_rows, votes = [], {s: 0.0 for s in STATES}
    for f in range(1, nfields + 1):
        m = fields == f; n = int(m.sum())
        if n == 0:
            continue
        h = field_hash(uniq[f]); area = n * px_area
        block = system != 'equatorial' and area > 4 * PLOT_M[system] ** 2  # one mapped polygon holding many farmers' plots
        if block:  # the block shows the whole asynchrony distribution: majority state, minority plots drained/flooded
            cal_state = max(STATES, key=lambda s: p_scene[s]); cal_water = water_scene[cal_state]
        elif system == 'equatorial':
            cum, cal_state = 0.0, 'harvested'
            for s in STATES:
                cum += EQUATORIAL[s][0]
                if h <= cum:
                    cal_state = s; break
            cal_water = EQUATORIAL[cal_state][1]
        else:
            cal_state, cal_water = calendar_state(system, nh_month + 0.5 + (2 * h - 1) * ASYNC_MONTHS)
        score = {s: (1 - w_img) * (1.0 if s == cal_state else 0.0) + (1 - w_img) * 0.25 * p_scene[s] for s in STATES}
        ev = None
        if cls is not None:
            fr = {k: float(cls[k][m].mean()) for k in ('water', 'green', 'ripe', 'bare')}
            ev = {k: round(v, 3) for k, v in fr.items()}
            evs = {'flooded': fr['water'] if fr['water'] >= 0.35 else 0.0, 'green': fr['green'] + (fr['water'] if fr['water'] < 0.35 else 0.0),
                   'ripe': fr['ripe'], 'harvested': fr['bare']}
            conf = min(1.0, area / (4 * 100.0))  # at least ~4 imagery pixels (10 m) for full weight
            for s in STATES:
                score[s] += w_img * conf * evs[s]
        state = max(STATES, key=lambda s: score[s])
        water = cal_water if state == cal_state else water_scene.get(state, 0.0)
        if state in WET and ev is not None and w_img > 0:
            img_w = min(1.0, ev['water'] / max(ev['water'] + ev['green'], 1e-3)) if state == 'green' else min(1.0, 0.5 + ev['water'])
            water = (1 - w_img) * water + w_img * img_w
        wet_share = 1.0 if state in WET else 0.0
        if block:  # share of wet plots in the block (calendar asynchrony, pulled toward the imagery state when it is recent)
            p_wet = p_scene['flooded'] + p_scene['green']
            wet_share = (1 - w_img) * p_wet + w_img * (1.0 if state in WET else 0.0)
            if state not in WET:  # minority flooded/green plots keep the wet-state water level
                wf = [water_scene[s] for s in WET if p_scene[s] > 0]
                water = max(wf) if wf else 0.0
        if wet_share < 0.15:
            water, wet_share = 0.0, 0.0
        drained_share = float(np.clip(1.0 - wet_share, 0.0, 1.0)) if water > 0 else 0.0
        R[m] = water; B[m] = drained_share
        votes[state] += area
        field_rows.append({'field': int(f), 'aux_id': int(uniq[f] % 256), 'area_m2': round(area), 'block': bool(block), 'state': state,
                           'water_fraction': round(float(water), 3), 'calendar_state': cal_state, 'drained_plot_share': round(drained_share, 3),
                           'imagery_fractions': ev})
    scene_state = max(STATES, key=lambda s: votes[s]) if any(votes.values()) else calendar_state(system, nh_month + .5)[0]
    paddy_area = float(paddy.sum() * px_area)
    water_fraction = float((R * (1 - B) * paddy).sum() * px_area / max(paddy_area, 1.0))
    block_area = sum(r['area_m2'] for r in field_rows if r['block'])
    plot_m = PLOT_M[system] if block_area >= 0.5 * paddy_area else 0.0  # individually mapped plots: their own edges are the bunds

    out = dict(
        schema_version=1,
        state=scene_state,
        water_fraction=round(water_fraction, 3),
        terraces=terraces,
        evidence={
            'cropping_system': system, 'rule': system_rule, 'koppen': koppen, 'latitude': round(lat, 4),
            'scene_month': month, 'month_source': month_source, 'hemisphere': 'north' if lat >= 0 else 'south',
            'seasonal_state': seas, 'calendar_prior': {s: round(v, 3) for s, v in p_scene.items()},
            'imagery': img_info or None,
            'imagery_rule': 'state evidence weighted by imagery-date proximity to the scene month (same 1, +-1 month 0.5, >= 2 months 0); '
                            'water = dark, low-greenness, bluish/low-saturation (or SCL water / low NDVI); green = excess-green >= 55% of the '
                            'scene vegetation reference; ripe = yellow-gold hue 28-62 deg, saturated, bright; else bare/harvested',
            'slope_deg_p50': round(slope_p50, 2), 'terrace_rule': 'median DEM slope inside paddy >= 3 deg',
            'paddy_area_m2': round(paddy_area), 'fields': len(field_rows),
            'state_area_m2': {s: round(v) for s, v in votes.items()},
        },
        fields=field_rows[:200],
        calendar={str(m): calendar_state(system, (m if lat >= 0 else (m + 5) % 12 + 1) + .5)[0] for m in range(1, 13)} if system != 'equatorial' else 'asynchronous',
        shader={'plot_m': plot_m, 'terrace_step_m': round(step_m, 2), 'row_dry': 0.6 if scene_state == 'green' else 0.0,
                'film_roughness': 0.08, 'water_linear_rgb': water_rgb, 'water_colour_source': water_src},
        scope='Appearance: expected rice-paddy state and visible water between plants from climate calendar + imagery; not observed flood extent.',
        generator_sha256=sha256_bytes(Path(__file__).read_bytes()),
        prepared_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
    )
    if water_fraction > 0:
        mask = np.zeros((H, W, 4), np.uint8)
        mask[..., 0] = np.rint(np.clip(R, 0, 1) * 255)
        mask[..., 1] = np.rint(np.clip(edge_m / EDGE_SCALE_M, 0, 1) * 255) * paddy
        mask[..., 2] = np.rint(np.clip(B, 0, 1) * 255)
        mask[..., 3] = np.rint(terrace_strength * 255) if terraces else 0
        out['mask'] = dict(write_png(mask, 'paddy_v1'), convention='RGBA8 linear on the class grid: R per-field water fraction (0 drained/not paddy), '
                           'G distance to field edge / 8 m, B drained-plot share, A terrace strength (slope 2-6 deg)')
    key['paddy_v1'] = out
    target = Path(output) if output else scene_path
    if target.resolve() == (ROOT / str(key.get('parent_scene', ''))).resolve():
        raise ValueError('refusing to write the parent scene')
    target.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
    return {'scene': target.name, 'state': scene_state, 'water_fraction': out['water_fraction'], 'terraces': terraces,
            'system': system, 'month': month, 'imagery_weight': w_img, 'fields': len(field_rows), 'mask': 'mask' in out,
            'plot_m': plot_m, 'state_area_m2': out['evidence']['state_area_m2']}


def main():
    p = argparse.ArgumentParser(); p.add_argument('scenes', nargs='+'); p.add_argument('--month', type=int)
    p.add_argument('--output', help='write a copy (single scene) instead of updating in place'); a = p.parse_args()
    if a.output and len(a.scenes) != 1:
        raise SystemExit('--output needs exactly one scene')
    for s in a.scenes:
        print(json.dumps(decide(s, a.month, a.output)))


if __name__ == '__main__':
    main()
