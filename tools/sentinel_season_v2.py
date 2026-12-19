"""MIT. Season-aware, single-date-first Sentinel-2 L2A TCI composites (global fallback imagery v2).

global_rasters.download_global() ranks a whole year by tile cloud percentage and fills each pixel from whichever date
is clear there, so a 600 m crop can mix April snow, June melt and September tundra ("cloud/snow diamonds"). This module
keeps the same sources, grids, SCL quality products and output schema but chooses dates deliberately:

1. Season policy (no location names): the scene month (scene utc/date keys, else June as in prepare_surface_classes)
   and hemisphere, the Koppen class of the scene's own ecology crop and WorldCover snow/ice share decide the acquisition
   window and whether snow is expected. Polar/subpolar scenes prefer the snow-free warm window; other climates the scene
   month +/- 1-2 (widened only if nothing usable). Unexpected SCL snow (class 11) counts as a hazard.
2. Every candidate acquisition DATE (all MGRS tiles of one overpass day) is scored from its own SCL over the requested
   footprints: clear share (core weighted over context), unexpected snow, month distance, age, low sun, nodata and
   haze (dark-object floor of clear core pixels relative to the clearest candidate).
3. Mosaic: the best date fills every pixel it observes clear; only remaining gaps come from the next dates, each
   radiometrically harmonised to the mosaic by a robust per-band gain/offset fitted on mutually clear pixels
   (recorded per source; skipped when the overlap is too small).
4. Output identical in format to global_rasters (PNG RGB, quality mask, nearest SCL classes, provider/licence fields),
   so every downstream consumer (surface classes, roof imagery, seabed, context ring) works unchanged.

No super-resolution or synthetic detail is added: the native 10 m TCI grid is kept (docs/SCENERY_OVERHAUL_V3.md, Imagery).
"""
import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

import global_rasters as gr

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 2
MOSAIC_READ_AHEAD = 6  # overpass dates read concurrently ahead of the compositing loop (performance only)
POLAR_CODES = {29, 30}            # ET, EF
SUBPOLAR_CODES = {19, 20, 23, 24, 27, 28}  # Dsc/Dsd/Dwc/Dwd/Dfc/Dfd
CLEAR = (4, 5, 6)                 # vegetation, not vegetated, water
SNOW = 11
AMBIGUOUS = (2, 7)                # dark/topographic shadow, unclassified


# ------------------------------------------------------------------ season policy
def scene_month(scene):
    """Like prepare_surface_classes.scene_month (explicit scene utc/date keys, else June), but preparation/fetch
    timestamps (`*_preparation`, `*prepared*`, `fetched*`) are not scene dates and are ignored."""
    for k, v in scene.items():
        if 'prepar' in k.lower() or 'fetch' in k.lower():
            continue
        values = [(k, v)] if isinstance(v, str) and ('utc' in k.lower() or k.lower() in ('date', 'datetime')) else []
        if isinstance(v, dict):
            values += [(k + '.' + kk, vv) for kk, vv in v.items()
                       if isinstance(vv, str) and kk.lower() in ('utc', 'scene_utc', 'date', 'requested_utc', 'prediction_utc')]
        for key, value in values:
            try:
                return dt.datetime.fromisoformat(value.replace('Z', '+00:00')[:25]).month, key
            except Exception:
                continue
    return 6, 'default_june'


def koppen(scene):
    eco = scene.get('ecology') or {}
    if not eco.get('file'):
        return None, 'no ecology crop'
    try:
        from ecology import ClimateSampler, CODES
        code, how = ClimateSampler(eco).at(scene['origin']['longitude'], scene['origin']['latitude'])
        return (int(code) or None), CODES[int(code)] + ' (' + how + ')'
    except Exception as error:  # recorded, never fatal
        return None, type(error).__name__ + ': ' + str(error)[:120]


def snow_ice_share(scene):
    """WorldCover class 70 (snow and ice) share of the prepared land-cover raster, if any."""
    lc = scene.get('landcover_raster') or {}
    path = ROOT / lc['file'] if lc.get('file') else None
    if not path or not path.exists():
        return 0.0
    a = np.asarray(Image.open(path))
    valid = a > 0
    return float((a[valid] == 70).mean()) if valid.any() else 0.0


def month_ring(center, half):
    return sorted({((center - 1 + d) % 12) + 1 for d in range(-half, half + 1)})


def month_distance(a, b):
    d = abs(a - b) % 12
    return min(d, 12 - d)


def season_policy(scene, month=None):
    lat = scene['origin']['latitude']
    m, source = (month, 'explicit') if month else scene_month(scene)
    code, code_info = koppen(scene)
    snow_share = snow_ice_share(scene)
    north = lat >= 0
    polar = code in POLAR_CODES or (abs(lat) >= 66 and code is None)
    subpolar = code in SUBPOLAR_CODES or abs(lat) >= 60
    explicit = source != 'default_june'
    if polar or subpolar:
        warm = [7, 8] if north else [1, 2]
        thaw = [6, 7, 8, 9] if north else [12, 1, 2, 3]
        windows = [sorted(set(warm) | ({m} if explicit and m in thaw else set())), thaw]
        rule = ('polar/subpolar: warm snow-free window (hemisphere-aware); an explicit scene month is kept when it is a '
                'thaw month, otherwise the warmest month is the target')
        target = m if explicit and m in windows[0] else warm[0]
    elif not explicit:
        # No scene date: representative state, not the arbitrary June default. Tropics: clearest date of any month
        # (month distance from the default is not penalised); extratropics: peak growing season of the hemisphere.
        if abs(lat) < 23.5 and (code is None or code <= 3):
            windows = [list(range(1, 13))]
            target = None
            rule = 'tropical, no scene date: clearest overpass of any month (no month preference)'
        else:
            target = 7 if north else 1
            windows = [month_ring(target, 1), month_ring(target, 2), month_ring(target, 3)]
            rule = 'extratropical, no scene date: hemisphere peak growing season (Jul north / Jan south) +/-1, widened if needed'
    else:
        windows = [month_ring(m, 1), month_ring(m, 2), month_ring(m, 3)]
        rule = 'scene month +/-1, widened to +/-2/+/-3 months only when no date is usable'
        target = m
    snow_expected = code == 30 or snow_share >= 0.15
    return {'scene_month': m, 'month_source': source, 'hemisphere': 'north' if north else 'south', 'koppen': code_info,
            'koppen_code': code, 'worldcover_snow_ice_share': round(snow_share, 4), 'snow_expected': snow_expected,
            'target_month': target, 'windows': windows, 'rule': rule}


# ------------------------------------------------------------------ candidates
def date_groups(bbox, cache, years, months):
    """All Sentinel-2 L2A items intersecting bbox in the given years/months, grouped by overpass day + platform."""
    groups, pages = {}, []
    for year in years:
        items, more = gr.search('sentinel-2-l2a', bbox, cache, year)
        pages += more
        for it in items:
            p = it['properties']
            when = dt.datetime.fromisoformat(p['datetime'].replace('Z', '+00:00'))
            if when.month not in months:
                continue
            key = when.strftime('%Y-%m-%d') + '/' + p.get('platform', '?')
            groups.setdefault(key, []).append(it)
    out = []
    for key, items in groups.items():
        items.sort(key=lambda it: (float(it['properties'].get('s2:nodata_pixel_percentage', 0)), it['id']))
        p0 = items[0]['properties']
        out.append({'key': key, 'date': key[:10], 'items': items,
                    'tile_cloud': min(float(it['properties'].get('eo:cloud_cover', 100)) for it in items),
                    'sun_elevation': max(float(it['properties'].get('view:sun_elevation', 90)) for it in items),
                    'datetime': p0['datetime']})
    return out, pages


def read_scl(group, bbox, width, height):
    """Nearest SCL labels of one overpass day on the output grid (first tile with data wins per pixel)."""
    labels = np.zeros((height, width), np.uint8)
    urls = []
    for it in group['items']:
        scl = it['assets'].get('scl')
        if not scl or gr.asset_resolution(scl) != 20:
            continue
        values, _, url = gr.read_asset(scl, 'imagery', bbox, width, height, [1], nearest=True)
        v = values[0]
        take = (labels == 0) & np.isfinite(v) & (v > 0)
        labels[take] = v[take].astype(np.uint8)
        urls.append(url)
        if (labels > 0).all():
            break
    return labels, urls


def prefetch_group(group, bbox, width, height, scl=True, rgb=None):
    """Queue concurrent reads (tools/global_rasters.prefetch_asset) of what read_scl / read_tci / read_boa will read for
    this overpass group; read order and compositing stay with those functions, so results are unchanged."""
    for it in group['items']:
        a = it['assets']
        if scl and a.get('scl') and gr.asset_resolution(a['scl']) == 20:
            gr.prefetch_asset(a['scl'], 'imagery', bbox, width, height, [1], nearest=True)
        if rgb == 'tci' and a.get('visual') and gr.asset_resolution(a['visual']) == 10:
            gr.prefetch_asset(a['visual'], 'imagery', bbox, width, height, [1, 2, 3])
        if rgb == 'boa':
            bands = [a.get(k) for k in ('red', 'green', 'blue')]
            if all(bands) and all(gr.asset_resolution(b) == 10 for b in bands):
                for b in bands:
                    gr.prefetch_asset(b, 'imagery', bbox, width, height, [1])


def read_tci(group, bbox, width, height):
    rgb = np.full((3, height, width), np.nan, np.float32)
    urls = []
    for it in group['items']:
        vis = it['assets'].get('visual')
        if not vis or gr.asset_resolution(vis) != 10:
            continue
        values, info, url = gr.read_asset(vis, 'imagery', bbox, width, height, [1, 2, 3])
        take = np.isnan(rgb[0]) & np.isfinite(values).all(0) & (values.sum(0) > 0)
        rgb[:, take] = values[:, take]
        urls.append(url)
        if np.isfinite(rgb[0]).all():
            break
    return rgb, urls


# BOA display encoding (product='boa'). L2A TCI is a clipped display product (saturates near 0.2 BOA reflectance, so
# bright deserts, salt pans and pale towns wash to 255). The B04/B03/B02 bottom-of-atmosphere reflectances are read
# instead and encoded so that the sRGB-decoded pixel value is BOA_EXPOSURE x reflectance (a typical open-orthophoto
# brightness), with a soft shoulder above BOA_KNEE (reflectance up to ~1 stays distinct, never clipped). Consumers
# recover reflectance with boa_reflectance(); the parameters are recorded in the product metadata ('radiometry').
BOA_EXPOSURE = 1.6
BOA_KNEE = 0.8
BOA_ENCODING = 'boa_srgb_shoulder_v1'
BOA_OFFSET_POLICY = ('reflectance = DN x STAC scale; the declared -0.1 offset is NOT applied: Earth Search sentinel-2-l2a '
                     'COGs were verified offset-free (clear-lake red DN 50-150, baselines 04.00-05.12)')


def boa_encode(reflectance):
    lin = np.clip(np.asarray(reflectance, np.float32), 0, None) * BOA_EXPOSURE
    a = BOA_KNEE
    lin = np.where(lin > a, a + (1 - a) * (1 - np.exp(-(lin - a) / (1 - a))), lin)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(np.clip(lin, 0.0031308, 1), 1 / 2.4) - 0.055)
    return np.clip(srgb * 255, 0, 255).astype(np.float32)


def boa_reflectance(dn):
    """Inverse of boa_encode: 8-bit (or float DN) -> BOA reflectance."""
    s = np.asarray(dn, np.float32) / 255
    lin = np.where(s <= 0.04045, s / 12.92, np.power((s + 0.055) / 1.055, 2.4))
    a = BOA_KNEE
    shoulder = lin > a
    lin = np.where(shoulder, a - (1 - a) * np.log(np.clip(1 - (lin - a) / (1 - a), 1e-6, 1)), lin)
    return lin / BOA_EXPOSURE


def read_boa(group, bbox, width, height):
    """B04/B03/B02 BOA reflectance (STAC raster:bands scale/offset per asset) encoded with boa_encode, same grid as TCI."""
    rgb = np.full((3, height, width), np.nan, np.float32)
    urls = []
    for it in group['items']:
        assets = [it['assets'].get(k) for k in ('red', 'green', 'blue')]
        if not all(assets) or any(gr.asset_resolution(a) != 10 for a in assets):
            continue
        bands = []
        for a in assets:
            info = (a.get('raster:bands') or [{}])[0]
            scale = float(info.get('scale', 1e-4))
            if not 0 < scale < 1e-2:
                raise ValueError('Unexpected Sentinel-2 BOA scale')
            values, _, url = gr.read_asset(a, 'imagery', bbox, width, height, [1])
            # BOA_OFFSET_POLICY: the Earth Search sentinel-2-l2a COGs hold reflectance x 10000 WITHOUT the +1000
            # baseline-04.00 offset (clear-lake red DN 50-150 for baselines 04.00-05.12), although STAC raster:bands
            # declares offset -0.1. Applying it would make dark water negative, so only the scale is used.
            bands.append(values[0] * scale)
            urls.append(url)
        values = np.stack(bands)
        enc = boa_encode(values)
        take = np.isnan(rgb[0]) & np.isfinite(values).all(0)
        rgb[:, take] = enc[:, take]
        if np.isfinite(rgb[0]).all():
            break
    return rgb, urls


def clear_mask(labels, spacing, snow_ok):
    ok = list(CLEAR) + ([SNOW] if snow_ok else [])
    clear = np.isin(labels, ok)
    hazard = ~np.isin(labels, ok + list(AMBIGUOUS) + ([] if snow_ok else [SNOW]))
    from scipy.ndimage import binary_dilation
    radius = max(1, math.ceil(20 / spacing))
    return clear & ~binary_dilation(hazard, iterations=radius, border_value=0)


def score_group(group, footprints, policy, now):
    """footprints: list of (name, bbox, width, height, weight). Returns score dict (higher is better)."""
    parts, total = {}, 0.0
    snow_ok = policy['snow_expected']
    for name, bbox, w, h, weight in footprints:
        spacing = gr.grid_dimensions(bbox, max(w, h), 10)[2]
        labels, _ = read_scl(group, bbox, w, h)
        valid = labels > 0
        clear = clear_mask(labels, min(spacing), snow_ok)
        snow = (labels == SNOW) & ~np.bool_(snow_ok)
        parts[name] = {'clear': round(float(clear.mean()), 4), 'nodata': round(float((~valid).mean()), 4),
                       'unexpected_snow': round(float(snow.mean()), 4)}
        total += weight * (clear.mean() - 1.0 * snow.mean() - 0.5 * (~valid).mean())
    # Haze: the dark-object floor (2nd percentile luminance of clear core pixels) rises with aerosol/haze; compared
    # across candidate dates of the same place in select_dates().
    name, bbox, w, h, _ = footprints[0]
    rgb, _ = read_tci(group, bbox, w, h)
    labels, _ = read_scl(group, bbox, w, h)
    ok = np.isin(labels, CLEAR) & np.isfinite(rgb).all(0)
    dark_floor = float(np.percentile(rgb.mean(0)[ok], 2)) if ok.sum() > 20 else None
    when = dt.datetime.fromisoformat(group['datetime'].replace('Z', '+00:00'))
    dmonth = month_distance(when.month, policy['target_month']) if policy['target_month'] else 0
    age = (now - when).days / 365.25
    low_sun = max(0.0, 25.0 - group['sun_elevation']) / 25.0
    score = total - 0.03 * dmonth - 0.02 * age - 0.15 * low_sun
    return {'score': round(float(score), 5), 'footprints': parts, 'dark_floor': None if dark_floor is None else round(dark_floor, 1), 'month_distance': dmonth, 'age_years': round(age, 2),
            'sun_elevation': round(group['sun_elevation'], 1), 'tile_cloud_percent': round(group['tile_cloud'], 2)}


def select_dates(footprints, cache, policy, years=None, max_scored=24, now=None):
    """Rank overpass dates for the footprints. footprints[0] is the core and decides acceptance."""
    now = now or dt.datetime.now(dt.timezone.utc)
    years = years or [now.year - 1, now.year - 2, now.year]
    years = [y for y in years if 2019 <= y <= now.year]
    union = [min(f[1][0] for f in footprints), min(f[1][1] for f in footprints),
             max(f[1][2] for f in footprints), max(f[1][3] for f in footprints)]
    tried, pages, ranked, used_window = [], [], [], None
    for window in policy['windows']:
        groups, more = date_groups(union, cache, years, set(window))
        pages += more
        # Tile cloud percentage only orders the (bounded) local SCL checks; acceptance is local.
        groups.sort(key=lambda g: (g['tile_cloud'] + (8 * month_distance(int(g['date'][5:7]), policy['target_month'])
                                                      if policy['target_month'] else 0), g['date']))
        scored = []
        for g in groups[:max_scored]:  # read every candidate's footprints concurrently; scoring below stays in order
            for k, (_, fb, fw, fh, _) in enumerate(footprints):
                prefetch_group(g, fb, fw, fh, rgb='tci' if k == 0 else None)
        for g in groups[:max_scored]:
            s = score_group(g, footprints, policy, now)
            scored.append((s['score'], g, s))
            tried.append({'date': g['key'], **s})
        floors = [s['dark_floor'] for _, _, s in scored if s.get('dark_floor') is not None]
        if floors:  # haze penalty relative to the clearest candidate: 0.006 per DN of raised dark floor
            low = min(floors)
            scored = [(sc - 0.006 * ((s.get('dark_floor') or low) - low), g, {**s, 'haze_penalty': round(0.006 * ((s.get('dark_floor') or low) - low), 4)})
                      for sc, g, s in scored]
        scored.sort(key=lambda t: (-t[0], t[1]['key']))
        ranked = scored; used_window = window
        if scored and scored[0][2]['footprints'][footprints[0][0]]['clear'] >= 0.9:
            break
    if not ranked:
        raise ValueError('No Sentinel-2 overpass within the seasonal windows')
    return ranked, {'policy': policy, 'window_used': used_window, 'years_searched': years, 'scored_dates': tried,
                    'catalog_pages': pages}


# ------------------------------------------------------------------ mosaic
def robust_fit(src, dst):
    """Per-band gain/offset dst ~ g*src+o on 2-98% trimmed pairs; clamped (no drastic recolouring)."""
    coeffs = []
    for b in range(3):
        x, y = src[b], dst[b]
        lo, hi = np.percentile(x, [2, 98])
        keep = (x >= lo) & (x <= hi)
        x, y = x[keep], y[keep]
        if x.size < 50 or np.std(x) < 1:
            g, o = 1.0, float(np.median(y - x)) if x.size else 0.0
        else:
            g, o = np.polyfit(x, y, 1)
        g = float(np.clip(g, 0.7, 1.4)); o = float(np.clip(o, -40, 40))
        coeffs.append([round(g, 4), round(o, 3)])
    return coeffs


def mosaic(bbox, width, height, ranked, policy, cache, label, max_dates=24, harmonise=True, product='tci'):
    """product='tci' (default, unchanged display TCI) or 'boa' (B04/B03/B02 BOA reflectance, boa_encode; no clipping)."""
    if product not in ('tci', 'boa'):
        raise ValueError('Unknown Sentinel-2 product')
    request = {'version': SCHEMA, 'kind': 'sentinel_season_v2', 'bbox': list(bbox), 'size': [width, height],
               'dates': [g['key'] for _, g, _ in ranked[:max_dates]], 'snow_expected': policy['snow_expected'],
               'harmonise': harmonise}
    if product == 'boa':
        request.update(product='boa', encoding=BOA_ENCODING, exposure=BOA_EXPOSURE, knee=BOA_KNEE)
    key = 'truthtracks://sentinel-season-v2/' + hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    hit = cache.get(key)
    if hit:
        ok = all((ROOT / hit[1][f]['file']).is_file() and hashlib.sha256((ROOT / hit[1][f]['file']).read_bytes()).hexdigest() == hit[1][f]['sha256']
                 for f in ('quality_mask', 'scene_classification'))
        if ok:
            return hit
    spacing = gr.grid_dimensions(bbox, max(width, height), 10)[2]
    pixels = np.zeros((3, height, width), np.float32)
    covered = np.zeros((height, width), bool)
    classes = np.zeros((height, width), np.uint8)
    amb_rgb = np.zeros_like(pixels); amb_cls = np.zeros_like(classes); amb_have = np.zeros_like(covered)
    snow_rgb = np.zeros_like(pixels); snow_cls = np.zeros_like(classes); snow_have = np.zeros_like(covered)
    sources = []
    dates = ranked[:max_dates]
    for index, (score, g, s) in enumerate(dates):
        if covered.all():
            break
        for _, ahead, _ in dates[index:index + MOSAIC_READ_AHEAD]:  # read the next dates while this one composites
            prefetch_group(ahead, bbox, width, height, rgb=product)
        labels, scl_urls = read_scl(g, bbox, width, height)
        clear = clear_mask(labels, min(spacing), policy['snow_expected'])
        if not (clear & ~covered).any() and amb_have.all():
            continue
        rgb, tci_urls = read_boa(g, bbox, width, height) if product == 'boa' else read_tci(g, bbox, width, height)
        finite = np.isfinite(rgb).all(0)
        use = clear & finite & ~covered
        coeffs = None
        if index and harmonise and use.any():
            both = covered & clear & finite
            if both.sum() >= 200:
                coeffs = robust_fit(rgb[:, both], pixels[:, both])
                for b in range(3):
                    rgb[b] = rgb[b] * coeffs[b][0] + coeffs[b][1]
                rgb = np.clip(rgb, 0, 255)
        pixels[:, use] = rgb[:, use]; classes[use] = labels[use]; covered |= use
        # Real but uncertain observations kept only as a last resort (first/best date wins).
        amb = np.isin(labels, AMBIGUOUS) & finite & ~amb_have
        amb_rgb[:, amb] = rgb[:, amb]; amb_cls[amb] = labels[amb]; amb_have |= amb
        sn = (labels == SNOW) & finite & ~snow_have & ~np.bool_(policy['snow_expected'])
        snow_rgb[:, sn] = rgb[:, sn]; snow_cls[sn] = SNOW; snow_have |= sn
        if use.any():
            sources.append({'id': ','.join(it['id'] for it in g['items']), 'overpass': g['key'],
                            'acquisition_datetime': g['datetime'], 'contributed_pixels': int(use.sum()),
                            'score': s, 'harmonisation_gain_offset_rgb': coeffs,
                            'urls': tci_urls, 'scl_urls': scl_urls})
        print(json.dumps({'stage': 'sentinel season v2', 'crop': label, 'overpass': g['key'], 'added': int(use.sum()),
                          'missing': int((~covered).sum())}), flush=True)
    fallback = np.zeros_like(covered)
    for have, rgbs, cls, why in ((amb_have, amb_rgb, amb_cls, 'dark_or_unclassified'), (snow_have, snow_rgb, snow_cls, 'unexpected_snow')):
        take = have & ~covered
        pixels[:, take] = rgbs[:, take]; classes[take] = cls[take]; covered |= take; fallback |= take
    if fallback.mean() > .2:
        raise ValueError('More than 20% of the crop has no clear observation in the ranked dates')
    if not covered.all():
        raise ValueError(f'{int((~covered).sum())} pixels unsupported after {len(sources)} dates; no fabricated fill')
    root = ROOT
    out = io.BytesIO(); Image.fromarray(np.moveaxis(np.rint(pixels).astype(np.uint8), 0, 2)).save(out, format='PNG')
    q = np.where(fallback, 128, 255).astype(np.uint8)
    qb = io.BytesIO(); Image.fromarray(q).save(qb, format='PNG'); qp = qb.getvalue(); qh = hashlib.sha256(qp).hexdigest()
    qpath = root / 'data/rasters' / ('sentinel_quality_' + qh[:16] + '.png'); qpath.write_bytes(qp)
    cb = io.BytesIO(); Image.fromarray(classes).save(cb, format='PNG'); cp = cb.getvalue(); ch = hashlib.sha256(cp).hexdigest()
    cpath = root / 'data/rasters' / ('sentinel_classes_' + ch[:16] + '.png'); cpath.write_bytes(cp)
    primary = sources[0] if sources else None
    years = sorted({s['acquisition_datetime'][:4] for s in sources})
    meta = {'provider': 'Copernicus Sentinel-2 L2A TCI via Earth Search/AWS', 'source_profile': 'global_baseline',
            'selection_policy': 'sentinel_season_v2', 'season_policy': policy, 'sources': sources,
            'primary_overpass': primary and primary['overpass'],
            'primary_share': round(primary['contributed_pixels'] / covered.size, 4) if primary else 0,
            'distinct_overpasses': len(sources),
            'response': {'extent': dict(zip(('xmin', 'ymin', 'xmax', 'ymax'), bbox)), 'width': width, 'height': height},
            'native_resolution_m': 10, 'output_spacing_m': spacing,
            'acquisition_year': int(primary['acquisition_datetime'][:4]) if primary else None,
            'fetched_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'regional_source_discovery_complete': False,
            'license': 'Copernicus Sentinel free, full and open use',
            'license_url': 'https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice',
            'attribution': 'Contains modified Copernicus Sentinel data (' + ', '.join(years) + ')',
            'selection': ('Overpass days scored from their own 20 m SCL over the core (and context) footprints: clear share, '
                          'unexpected snow, month distance to the season target, age, low sun, nodata. The best day fills every '
                          'pixel it sees clear; later days fill only remaining gaps, harmonised per band (gain/offset on mutually '
                          'clear pixels). SCL dark/unclassified and unexpected-snow pixels are a last resort (quality 128).'),
            'quality_mask': {'file': qpath.relative_to(root).as_posix(), 'sha256': qh, 'clear_value': 255,
                             'dark_or_unclassified_value': 128, 'ambiguous_pixels': int(fallback.sum()), 'pixels': covered.size},
            'scene_classification': {'file': cpath.relative_to(root).as_posix(), 'sha256': ch, 'width': width, 'height': height,
                                     'native_resolution_m': 20, 'snow_ice_value': 11, 'snow_ice_pixels': int((classes == SNOW).sum()),
                                     'method': 'Nearest SCL labels of exactly the overpass that supplied each RGB pixel.'},
            'limitations': ['Global 10 m fallback: no national/regional open orthophoto covers this footprint (see imagery provider registry).',
                            'TCI is display RGB, not calibrated albedo; SCL cloud/snow labels can be wrong (thin cloud, shadow).',
                            'Gap pixels from other overpasses are harmonised by a global per-band linear fit, not per-surface BRDF.',
                            'Native 10 m spacing kept; no super-resolution (no licence-clean, non-hallucinating open model).']}
    if product == 'boa':
        meta['provider'] = 'Copernicus Sentinel-2 L2A BOA reflectance (B04/B03/B02) via Earth Search/AWS'
        meta['radiometry'] = {'product': 'L2A bottom-of-atmosphere reflectance B04/B03/B02 (STAC raster:bands scale/offset)',
                              'encoding': BOA_ENCODING, 'exposure': BOA_EXPOSURE, 'shoulder_knee_linear': BOA_KNEE,
                              'definition': 'sRGB-decoded value L = exposure x reflectance below the knee; above it '
                                            'L = k + (1-k)(1-exp(-(x-k)/(1-k))) (soft shoulder, never clipped). '
                                            'Inverse: tools/sentinel_season_v2.boa_reflectance().',
                              'offset_policy': BOA_OFFSET_POLICY,
                              'tci_used_for': 'date scoring dark-object haze floor only'}
        meta['limitations'] = [meta['limitations'][0],
                               'BOA reflectance of three narrow bands is not broadband albedo or calibrated colourimetry; '
                               'Lambertian, no BRDF/terrain-illumination correction. SCL cloud/snow labels can be wrong.',
                               *meta['limitations'][2:]]
    return cache.put(key, out.getvalue(), meta)
