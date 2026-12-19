"""Surface classes v3: imagery decides WHAT ground surface is where.

Pure, location-agnostic functions (numpy/scipy only; no scene I/O) used by
tools/prepare_surface_classes.py. Nothing here is keyed to a place: every rule
is a function of measured imagery features, optional NIR, WorldCover / OSM
families, terrain slope/elevation, existing soft-mask priors and the scene's
biome (itself derived from latitude, elevation, Koppen-Geiger and cover
histograms).

Raster convention (identical to ground_materials masks):
  * Extent = ground_materials.extent_m, local ENU metres about scene origin.
  * Row 0 = north edge, column 0 = west edge; pixel (i, j) centre is at
    east = west + (j + .5) / W * (east - west), north = north - (i + .5) / H * (north - south).
  * UE: X = east * 100 cm, Y = -north * 100 cm, so the material UV is
    u = (X - west*100) / (span_e*100), v = (Y + north*100) / (span_n*100).

Classes (16). weights0..3 RGBA8 pack 4 classes each, linear UNORM, summing to
255 on land pixels and 0 on no-coverage pixels (water bodies and building
footprints keep the existing renderer behaviour).
"""
import math

import numpy as np
from scipy import ndimage

CLASSES = ['grass', 'dry_grass', 'forest_floor', 'soil',
           'sand', 'rock', 'snow_ice', 'gravel',
           'asphalt', 'concrete', 'paving', 'mud_wetland',
           'crop_green', 'crop_bare', 'pasture', 'special']
C = {name: i for i, name in enumerate(CLASSES)}
N_CLASSES = len(CLASSES)
EXCLUDED = 255  # no coverage (water / building footprint)
PACKING = {'weights%d' % k: {'rgba'[j]: CLASSES[4 * k + j] for j in range(4)} for k in range(4)}

# Plausible linear albedo targets for the far-field tint (median luminance).
# (nominal, low, high); soil/sand keep part of their observed relative
# brightness inside [low, high] so that pale caliche and dark humus differ.
TARGET_ALBEDO = {
    'grass': (0.17, 0.15, 0.20), 'dry_grass': (0.25, 0.22, 0.28), 'forest_floor': (0.10, 0.08, 0.12),
    'soil': (0.18, 0.13, 0.26), 'sand': (0.38, 0.33, 0.45), 'rock': (0.20, 0.14, 0.28),
    'snow_ice': (0.80, 0.70, 0.88), 'gravel': (0.25, 0.20, 0.30), 'asphalt': (0.08, 0.06, 0.11),
    'concrete': (0.30, 0.25, 0.36), 'paving': (0.25, 0.20, 0.30), 'mud_wetland': (0.10, 0.07, 0.13),
    'crop_green': (0.18, 0.15, 0.22), 'crop_bare': (0.17, 0.12, 0.24), 'pasture': (0.19, 0.16, 0.23),
    'special': (0.18, 0.08, 0.40)}
RELATIVE_BRIGHTNESS_EXPONENT = {'soil': 0.5, 'sand': 0.5, 'rock': 0.4, 'crop_bare': 0.5, 'special': 0.6}

CLASS_COLOURS = np.array([
    (70, 175, 60), (210, 195, 95), (25, 95, 45), (140, 92, 52),
    (245, 220, 150), (120, 120, 132), (235, 248, 255), (176, 166, 150),
    (38, 38, 44), (196, 196, 190), (205, 110, 90), (60, 115, 135),
    (150, 230, 40), (170, 130, 200), (120, 200, 160), (255, 60, 200)], dtype=np.uint8)
NO_COVERAGE_COLOUR = (20, 28, 90)

# Niche land uses: scene-level 'special' channel plus generic fallback class
# used when no dedicated asset exists (renderer falls back to that layer).
SPECIAL_FALLBACK = {
    'paddy': 'crop_green', 'vineyard': 'crop_bare', 'orchard': 'grass', 'tea_plantation': 'crop_green',
    'palm_plantation': 'forest_floor', 'greenhouse': 'concrete', 'salt_pan': 'sand', 'quarry': 'gravel',
    'golf': 'grass', 'cemetery': 'grass', 'airfield': 'grass', 'mangrove': 'mud_wetland', 'bog': 'mud_wetland',
    'tundra': 'dry_grass'}
ROW_SPECIALS = {'vineyard', 'orchard', 'tea_plantation', 'palm_plantation'}

# Crop state codes for aux.B
CROP_STATE = {'bare': 0, 'green': 85, 'ripe': 170, 'harvested': 255}

BIOMES = ['tropical_rainforest', 'tropical_savanna', 'arid_desert', 'mediterranean', 'temperate',
          'boreal', 'arctic_tundra', 'alpine', 'wetland']
KOPPEN_CODES = ['unknown', 'Af', 'Am', 'Aw', 'BWh', 'BWk', 'BSh', 'BSk', 'Csa', 'Csb', 'Csc', 'Cwa', 'Cwb', 'Cwc',
                'Cfa', 'Cfb', 'Cfc', 'Dsa', 'Dsb', 'Dsc', 'Dsd', 'Dwa', 'Dwb', 'Dwc', 'Dwd', 'Dfa', 'Dfb', 'Dfc',
                'Dfd', 'ET', 'EF']

# WorldCover-like family codes (also used for OSM soft families)
WC_TREE, WC_SHRUB, WC_GRASS, WC_CROP, WC_BUILT, WC_BARE, WC_SNOW, WC_WATER, WC_WETLAND, WC_MANGROVE, WC_MOSS = \
    10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100
FAM_ROCKY = 61  # OSM bare_rock/scree: bare family defaulting to rock; imagery may say gravel
FAM_GLACIER = 71  # OSM natural=glacier: snow/ice family; dark debris inside -> gravel/rock

# Land-use codes (per-pixel, from OSM / CDL / WorldCover)
LU_NONE, LU_CROP, LU_PASTURE, LU_SPECIAL = 0, 1, 2, 3


# ----------------------------------------------------------------- colour
def srgb_to_linear(x):
    a = np.asarray(x, dtype=np.float32)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x):
    a = np.clip(np.asarray(x, dtype=np.float32), 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1 / 2.4) - 0.055).astype(np.float32)


def luminance(lin):
    return (lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722).astype(np.float32)


# ------------------------------------------------------------------ grids
def make_grid(extent, spacing_m, cap=4096):
    """Grid on a ground-mask extent. Pixel count = ceil(span / spacing), capped."""
    if not (math.isfinite(spacing_m) and spacing_m > 0):
        raise ValueError('spacing must be positive')
    span_e = extent['east_m'] - extent['west_m']
    span_n = extent['north_m'] - extent['south_m']
    width = min(cap, max(1, math.ceil(span_e / spacing_m - 1e-9)))
    height = min(cap, max(1, math.ceil(span_n / spacing_m - 1e-9)))
    return {'width': width, 'height': height, 'extent_m': dict(extent),
            'spacing_m': [span_e / width, span_n / height]}


def pixel_centres(grid):
    e = grid['extent_m']
    east = e['west_m'] + (np.arange(grid['width']) + .5) / grid['width'] * (e['east_m'] - e['west_m'])
    north = e['north_m'] - (np.arange(grid['height']) + .5) / grid['height'] * (e['north_m'] - e['south_m'])
    return east, north


def block_reduce(a, f):
    """Mean over f x f blocks (crops the remainder). Works on 2D/3D arrays."""
    if f <= 1:
        return a, 0, 0
    h, w = a.shape[0] // f, a.shape[1] // f
    b = a[:h * f, :w * f].astype(np.float32)
    shape = (h, f, w, f) + a.shape[2:]
    return b.reshape(shape).mean(axis=(1, 3)), a.shape[0] - h * f, a.shape[1] - w * f


def resample_to_grid(src, src_extent, grid, order=1, reduce=True):
    """Sample a north-up raster covering src_extent at grid pixel centres.

    Finer sources are first box-averaged to roughly the grid spacing so that
    sampling does not alias (e.g. 0.14 m DRAPP to a 0.5 m grid). Pixels outside
    the source clamp to its edge (mode='nearest')."""
    src = np.asarray(src)
    H, W = src.shape[:2]
    ext = dict(src_extent)
    res_x = (ext['east_m'] - ext['west_m']) / W
    res_y = (ext['north_m'] - ext['south_m']) / H
    if reduce:
        f = int(min(grid['spacing_m'][0] / res_x, grid['spacing_m'][1] / res_y))
        if f >= 2:
            src, cut_r, cut_c = block_reduce(src, f)
            ext['east_m'] -= cut_c * res_x
            ext['south_m'] += cut_r * res_y
            H, W = src.shape[:2]
            res_x *= f
            res_y *= f
    east, north = pixel_centres(grid)
    col = (east - ext['west_m']) / res_x - .5
    row = (ext['north_m'] - north) / res_y - .5
    rr, cc = np.meshgrid(row.astype(np.float32), col.astype(np.float32), indexing='ij')
    if src.ndim == 2:
        return ndimage.map_coordinates(src.astype(np.float32), [rr, cc], order=order, mode='nearest').astype(np.float32)
    out = np.empty((grid['height'], grid['width'], src.shape[2]), dtype=np.float32)
    for k in range(src.shape[2]):
        out[..., k] = ndimage.map_coordinates(src[..., k].astype(np.float32), [rr, cc], order=order, mode='nearest')
    return out


def sample_categorical(classes, src_extent, grid):
    """Nearest-cell lookup (floor), identical to prepare_surface_mask.classify."""
    east, north = pixel_centres(grid)
    h, w = classes.shape
    e = src_extent
    x = np.floor((east - e['west_m']) / (e['east_m'] - e['west_m']) * w).astype(int)
    y = np.floor((e['north_m'] - north) / (e['north_m'] - e['south_m']) * h).astype(int)
    inside = (x[None, :] >= 0) & (x[None, :] < w) & (y[:, None] >= 0) & (y[:, None] < h)
    v = classes[np.clip(y, 0, h - 1)[:, None], np.clip(x, 0, w - 1)[None, :]]
    return np.where(inside, v, 0).astype(np.uint8)


def slope_and_elevation(heights, terrain, grid, base_elevation_m=0.0):
    """Slope (deg) and absolute elevation bilinearly sampled at grid centres.
    heights: (rows north->south, cols west->east) relative metres."""
    hts = np.asarray(heights, dtype=np.float64)
    ny, nx = hts.shape
    dy = (terrain['north_m'] - terrain['south_m']) / max(ny - 1, 1)
    dx = (terrain['east_m'] - terrain['west_m']) / max(nx - 1, 1)
    gy, gx = np.gradient(hts, dy, dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    east, north = pixel_centres(grid)
    col = (east - terrain['west_m']) / dx
    row = (terrain['north_m'] - north) / dy
    rr, cc = np.meshgrid(row, col, indexing='ij')
    s = ndimage.map_coordinates(slope, [rr, cc], order=1, mode='nearest').astype(np.float32)
    z = ndimage.map_coordinates(hts, [rr, cc], order=1, mode='nearest').astype(np.float32) + base_elevation_m
    return s, z


# --------------------------------------------------------------- features
def imagery_features(rgb_dn, spacing_m=1.0, red=None, nir=None, nir_valid=None):
    """Per-pixel features from HxWx3 sRGB DN (0-255, float ok).

    exg  : excess green on chromatic coords (2g-r-b)/(r+g+b)
    vari : visible atmospherically resistant index (G-R)/(G+R-B)
    ndvi : (NIR-R)/(NIR+R) from NAIP DN when NIR present, else None
    vegp : vegetation presence 0..1 (NDVI-based where NIR valid else RGB)
    lush : green (not dry) vegetation
    """
    dn = np.asarray(rgb_dn, dtype=np.float32)
    R, G, B = dn[..., 0], dn[..., 1], dn[..., 2]
    s = R + G + B + 1e-3
    lin = srgb_to_linear(dn / 255.0)
    Y = luminance(lin)
    exg = (2 * G - R - B) / s
    den = G + R - B
    vari = np.clip(np.where(np.abs(den) > 1.0, (G - R) / np.where(np.abs(den) > 1.0, den, 1.0), 0.0), -1, 1)
    mx = dn.max(-1)
    sat = (mx - dn.min(-1)) / np.maximum(mx, 1.0)
    warm = (R - B) / s
    logy = np.log(Y + 0.01)
    win = max(3, int(round(3.0 / max(spacing_m, 1e-3))) | 1)
    m = ndimage.uniform_filter(logy, win)
    tex = np.sqrt(np.maximum(ndimage.uniform_filter(logy * logy, win) - m * m, 0)).astype(np.float32)
    vegp_rgb = np.clip((vari + 0.03) / 0.12, 0, 1) * (exg > -0.01)
    lush_rgb = (vari > 0.05) & (exg > 0.03)
    sparse_rgb = (vari > -0.08) & (exg > -0.02) & ~lush_rgb
    out = {'Y': Y, 'exg': exg.astype(np.float32), 'vari': vari.astype(np.float32), 'sat': sat.astype(np.float32),
           'warm': warm.astype(np.float32), 'tex': tex, 'ndvi': None, 'nir_valid': None}
    if nir is not None and red is not None:
        nirf = np.asarray(nir, dtype=np.float32)
        redf = np.asarray(red, dtype=np.float32)
        ndvi = np.where(nirf + redf > 0, (nirf - redf) / np.maximum(nirf + redf, 1e-3), 0).astype(np.float32)
        valid = np.ones(ndvi.shape, bool) if nir_valid is None else np.asarray(nir_valid, bool)
        valid &= (nirf + redf) >= 32  # dark-shadow instability guard
        vegp_n = np.clip((ndvi - 0.12) / 0.25, 0, 1)
        out['ndvi'] = ndvi
        out['nir_valid'] = valid
        out['vegp'] = np.where(valid, vegp_n, vegp_rgb).astype(np.float32)
        out['lush'] = np.where(valid, (ndvi > 0.38) & (vari > -0.02), lush_rgb)
        out['sparse'] = np.where(valid, (ndvi > 0.15) & ~out['lush'], sparse_rgb)
    else:
        out['vegp'] = vegp_rgb.astype(np.float32)
        out['lush'] = lush_rgb
        out['sparse'] = sparse_rgb
    return out


# ------------------------------------------------------------------ biome
def treeline_m(latitude):
    """Rough global climatic treeline elevation (m) vs latitude."""
    a = abs(latitude)
    return float(np.clip(3900 - max(0.0, a - 25) * 95, 0, 3900))


def koppen_biome(code, latitude):
    a = abs(latitude)
    name = KOPPEN_CODES[code] if 0 <= code < len(KOPPEN_CODES) else 'unknown'
    if code in (1, 2):
        return 'tropical_rainforest', name
    if code == 3:
        return 'tropical_savanna', name
    if code in (4, 5):
        return 'arid_desert', name
    if code == 6:
        return ('tropical_savanna' if a < 30 else 'arid_desert'), name
    if code == 7:
        return 'temperate', name  # cold semi-arid steppe: dry temperate grassland
    if code == 8:
        return 'mediterranean', name  # Csa (hot dry summer) is Mediterranean at any latitude (Tuscany, Provence, Adriatic)
    if code in (9, 10):
        return ('mediterranean' if a < 42 else 'temperate'), name  # poleward Csb = oceanic (e.g. Pacific NW)
    if code in (11, 12, 13):
        return ('tropical_savanna' if a < 23.5 else 'temperate'), name  # tropical highland Cw
    if code in (14, 15, 16, 17, 18, 21, 22, 25, 26):
        return 'temperate', name
    if code in (19, 20, 23, 24, 27, 28):
        return 'boreal', name
    if code == 29:
        return ('arctic_tundra' if a >= 50 else 'alpine'), name
    if code == 30:
        return ('arctic_tundra' if a >= 60 else 'alpine'), name
    return None, name


def classify_biome(latitude, elevation_m, koppen_code=None, wc_fractions=None, veg_fraction=None,
                   osm_wetland_fraction=0.0, max_elevation_m=None):
    """Scene-level biome from global, location-agnostic rules.

    Returns {'id', 'confidence', 'scores', 'reasons', 'aridity'}."""
    wc = {int(k): float(v) for k, v in (wc_fractions or {}).items()}
    tree = wc.get(WC_TREE, 0.0)
    bare = wc.get(WC_BARE, 0.0)
    snow = wc.get(WC_SNOW, 0.0)
    moss = wc.get(WC_MOSS, 0.0)
    grassy = wc.get(WC_GRASS, 0.0) + wc.get(WC_SHRUB, 0.0)
    wet = wc.get(WC_WETLAND, 0.0) + wc.get(WC_MANGROVE, 0.0)
    built = wc.get(WC_BUILT, 0.0)
    a = abs(latitude)
    # Dense cities: a low imagery vegetation fraction measures pavement and roofs, not dryness. Use the vegetation share of
    # the unbuilt land, and no imagery desert vote at all where WorldCover is mostly built-up (regional realism v1).
    if veg_fraction is not None and built > 0.0:
        veg_fraction = min(1.0, veg_fraction / max(1.0 - built, 0.15))
    urban = built >= 0.45
    scores = {b: 0.0 for b in BIOMES}
    reasons = []
    k_biome = None
    if koppen_code:
        k_biome, name = koppen_biome(int(koppen_code), latitude)
        if k_biome:
            scores[k_biome] += 3.0
            reasons.append('Koppen-Geiger %s -> %s (+3)' % (name, k_biome))
    else:
        reasons.append('no Koppen-Geiger climate; latitude/cover fallback')
        if a < 23.5:
            fb = 'tropical_rainforest' if tree > 0.5 else 'tropical_savanna'
        elif a < 35:
            fb = 'arid_desert' if bare > 0.5 else 'mediterranean'
        elif a < 55:
            fb = 'temperate'
        elif a < 66:
            fb = 'boreal'
        else:
            fb = 'arctic_tundra'
        scores[fb] += 2.0
        reasons.append('latitude %.1f fallback -> %s (+2)' % (latitude, fb))
    tl = treeline_m(latitude)
    elev = float(elevation_m)
    if elev > tl - 300 and a < 66:
        bonus = 3.5 if (bare + snow + moss + grassy) > 0.3 or tree < 0.3 else 2.0
        scores['alpine'] += bonus
        reasons.append('elevation %.0f m vs treeline ~%.0f m -> alpine (+%.1f)' % (elev, tl, bonus))
    elif max_elevation_m is not None and max_elevation_m > tl and a < 66:
        scores['alpine'] += 1.0
        reasons.append('scene maximum %.0f m above treeline ~%.0f m (+1)' % (max_elevation_m, tl))
    if a >= 66:
        scores['arctic_tundra'] += 2.0
        reasons.append('|latitude| >= 66 (+2 tundra)')
    if snow + moss > 0.15:
        tgt = 'arctic_tundra' if a >= 55 else 'alpine'
        scores[tgt] += 1.0
        reasons.append('WorldCover snow+moss %.0f%% (+1 %s)' % (100 * (snow + moss), tgt))
    if wet + osm_wetland_fraction > 0.3:
        scores['wetland'] += 4.0
        reasons.append('wetland cover %.0f%% (+4)' % (100 * (wet + osm_wetland_fraction)))
    if bare > 0.6 and (veg_fraction is None or veg_fraction < 0.2) and a < 55 and elev < tl - 300:
        scores['arid_desert'] += 1.5
        reasons.append('WorldCover bare %.0f%% with low vegetation (+1.5 desert)' % (100 * bare))
    if tree > 0.5 and a < 20 and elev < tl - 300:
        scores['tropical_rainforest'] += 1.5
        reasons.append('tropical tree cover %.0f%% (+1.5)' % (100 * tree))
    if tree > 0.4 and 50 <= a < 66:
        scores['boreal'] += 1.0
        reasons.append('high-latitude tree cover (+1 boreal)')
    if grassy > 0.5 and a < 25:
        scores['tropical_savanna'] += 1.0
        reasons.append('tropical grass/shrub cover (+1 savanna)')
    if veg_fraction is not None and veg_fraction < 0.08 and a < 55 and elev < tl and not urban:
        scores['arid_desert'] += 1.0
        reasons.append('imagery vegetation fraction %.2f (+1 desert)' % veg_fraction)
    best = max(scores, key=scores.get)
    total = sum(v for v in scores.values() if v > 0) or 1.0
    ranked = sorted(scores.values(), reverse=True)
    conf = scores[best] / total
    if ranked[1] > 0:
        conf = min(conf, 0.5 + 0.5 * (ranked[0] - ranked[1]) / ranked[0])
    if scores[best] <= 0:
        best, conf = 'temperate', 0.1
        reasons.append('no evidence; default temperate')
    aridity = 'humid'
    if koppen_code in (4, 5) or best == 'arid_desert':
        aridity = 'arid'
    elif koppen_code in (6, 7, 8, 9, 10, 3) or (veg_fraction is not None and veg_fraction < 0.25 and not urban):
        aridity = 'semi_arid' if koppen_code not in (9, 10) or a < 42 else 'humid'
    return {'id': best, 'confidence': round(float(conf), 3), 'scores': {k: round(v, 2) for k, v in scores.items() if v},
            'reasons': reasons, 'aridity': aridity, 'koppen': KOPPEN_CODES[int(koppen_code)] if koppen_code else None,
            'treeline_m': round(tl), 'elevation_m': round(elev)}


# --------------------------------------------------------- OSM tag maps
_SURFACE = {
    'asphalt': 'asphalt', 'paved': 'asphalt', 'chipseal': 'asphalt', 'tartan': 'asphalt', 'metal': 'concrete',
    'concrete': 'concrete', 'concrete:plates': 'concrete', 'concrete:lanes': 'concrete', 'cement': 'concrete',
    'paving_stones': 'paving', 'paving_stones:lanes': 'paving', 'sett': 'paving', 'cobblestone': 'paving',
    'unhewn_cobblestone': 'paving', 'bricks': 'paving', 'brick': 'paving', 'grass_paver': 'paving', 'stone': 'paving',
    'gravel': 'gravel', 'fine_gravel': 'gravel', 'compacted': 'gravel', 'pebblestone': 'gravel', 'shingle': 'gravel',
    'unpaved': 'soil', 'dirt': 'soil', 'earth': 'soil', 'ground': 'soil', 'clay': 'soil',
    'mud': 'mud_wetland', 'sand': 'sand', 'grass': 'grass', 'rock': 'rock', 'snow': 'snow_ice', 'ice': 'snow_ice'}


def surface_tag_class(value):
    if not value:
        return None
    return _SURFACE.get(str(value).split(';')[0].strip().lower())


def road_class(tags):
    """Class for a mapped linear way (vehicle road, track, footway)."""
    tags = tags or {}
    explicit = surface_tag_class(tags.get('surface'))
    if explicit:
        return explicit
    hw = tags.get('highway')
    if hw == 'track':
        grade = tags.get('tracktype')
        return 'asphalt' if grade == 'grade1' else ('gravel' if grade == 'grade2' else 'soil')
    if hw in ('path', 'bridleway'):
        return 'soil'
    if hw in ('footway', 'pedestrian', 'steps'):
        colour = str(tags.get('surface:colour', '')).lower()
        return 'paving' if colour in ('red', 'brown', 'yellow', 'orange') else 'concrete'
    if hw in ('cycleway',):
        return 'asphalt'
    return 'asphalt'


def landcover_rule(tags):
    """Map an OSM area to (hard_class, soft_family, landuse_code, special_name).

    hard_class overrides imagery (paved/mapped mineral surfaces); soft_family
    replaces the WorldCover family so imagery still decides green/dry/bare;
    landuse_code marks crop/pasture/special land use."""
    t = tags or {}
    natural, landuse, leisure, amenity = t.get('natural'), t.get('landuse'), t.get('leisure'), t.get('amenity')
    crop = str(t.get('crop', '')).lower()
    hard = soft = special = None
    lu = LU_NONE
    if natural in ('water', 'bay') or t.get('waterway') == 'riverbank' or landuse in ('reservoir', 'basin'):
        return 'EXCLUDE', None, LU_NONE, None
    if natural in ('wood',) or landuse == 'forest':
        soft = WC_TREE
    elif natural in ('scrub', 'heath'):
        soft = WC_SHRUB
    elif natural == 'grassland' or landuse in ('grass', 'village_green', 'recreation_ground') or leisure in ('park', 'pitch', 'garden'):
        soft = WC_GRASS
    elif natural == 'wetland':
        kind = t.get('wetland')
        soft = WC_GRASS if kind in ('wet_meadow',) else WC_WETLAND
        if kind == 'mangrove':
            special = 'mangrove'
        elif kind in ('bog', 'fen'):
            special = 'bog'
    elif natural == 'mud':
        hard = 'mud_wetland'
    elif natural == 'sand' or (natural == 'beach' and t.get('surface', 'sand') == 'sand'):
        hard = 'sand'
    elif natural in ('beach', 'shingle'):
        hard = surface_tag_class(t.get('surface')) or 'gravel'
    elif natural == 'bare_rock' or natural == 'scree':
        soft = FAM_ROCKY
    elif natural == 'glacier':
        soft = FAM_GLACIER
    if landuse == 'meadow':
        soft = WC_GRASS
        if t.get('meadow') in ('pasture', 'agricultural'):
            lu = LU_PASTURE
    if landuse in ('pasture', 'grazing') or t.get('meadow') == 'pasture' or landuse == 'animal_keeping':
        soft, lu = WC_GRASS, LU_PASTURE
    if landuse in ('farmland', 'farm', 'allotments') or (landuse == 'meadow' and crop):
        soft, lu = WC_CROP, LU_CROP
        if 'rice' in crop or landuse == 'paddy':
            special = 'paddy'
    if landuse == 'paddy' or t.get('farmland') == 'paddy':
        soft, lu, special = WC_CROP, LU_SPECIAL, 'paddy'
    if landuse == 'vineyard':
        soft, lu, special = WC_CROP, LU_SPECIAL, 'vineyard'
    if landuse == 'orchard':
        soft, lu = WC_GRASS, LU_SPECIAL
        special = {'tea': 'tea_plantation', 'tea_plants': 'tea_plantation', 'oil_palm': 'palm_plantation',
                   'palm_trees': 'palm_plantation'}.get(str(t.get('trees', '')).lower(), 'orchard')
    if landuse == 'plantation' or t.get('crop') in ('tea',):
        soft, lu, special = WC_CROP, LU_SPECIAL, ('tea_plantation' if 'tea' in crop or t.get('crop') == 'tea' else 'palm_plantation')
    if landuse in ('greenhouse_horticulture',) or t.get('building') == 'greenhouse':
        hard, lu, special = 'concrete', LU_SPECIAL, 'greenhouse'
    if landuse == 'salt_pond':
        hard, lu, special = 'sand', LU_SPECIAL, 'salt_pan'
    if landuse == 'quarry':
        hard, lu, special = 'gravel', LU_SPECIAL, 'quarry'
    if leisure == 'golf_course':
        soft, lu, special = WC_GRASS, LU_SPECIAL, 'golf'
    if landuse == 'cemetery' or amenity == 'grave_yard':
        soft, lu, special = WC_GRASS, LU_SPECIAL, 'cemetery'
    if t.get('aeroway') == 'aerodrome':
        soft, lu, special = WC_GRASS, LU_SPECIAL, 'airfield'
    if special == 'mangrove' or special == 'bog':
        lu = LU_SPECIAL
    if landuse in ('construction', 'brownfield', 'landfill'):
        hard = surface_tag_class(t.get('surface')) or 'soil'
    if amenity == 'parking' or landuse == 'parking':
        hard = surface_tag_class(t.get('surface')) or 'asphalt'
    if t.get('highway') in ('pedestrian', 'footway') or t.get('place') == 'square' or 'area:highway' in t:
        hard = surface_tag_class(t.get('surface')) or 'paving'
    if hard is None and soft is None and t.get('surface'):
        hard = surface_tag_class(t.get('surface'))
    return hard, soft, lu, special


# --------------------------------------------------------- classification
def _arr(F, key, shape, dtype=np.float32, fill=0):
    v = F.get(key)
    return np.full(shape, fill, dtype) if v is None else v


def snow_colour_mask(Y, sat, warm):
    """Snow/ice colour: bright, unsaturated, blue >= red (sunlit) or clearly
    blue-shifted shaded snow. Warm pale pumice/caliche/sand fails warm <= 0."""
    return ((Y > 0.45) & (sat < 0.15) & (warm <= 0.0)) | ((Y > 0.22) & (warm < -0.02) & (sat < 0.35))


def snow_support(F, fam, p_snow=None):
    """Evidence beyond colour: WorldCover snow/ice, the natural-surfaces snow
    prior (includes Sentinel SCL snow observations), or - only for fine
    (<= 2 m) imagery where clouds are not plausible patches - elevation near
    or above the treeline / polar latitude."""
    s = np.isin(fam, (WC_SNOW, FAM_GLACIER))
    if p_snow is not None:
        s = s | (p_snow > 0.3)
    if F.get('fine_imagery') and F.get('elev') is not None:
        s = s | (F['elev'] >= F.get('treeline_m', 1e9) - 800) | (abs(F.get('latitude', 0.0)) >= 60)
    return s


def classify_pixels(F, biome='temperate', snow_context=False):
    """Hard per-pixel class labels (uint8; 255 = no coverage).

    F (dict of HxW arrays, all optional except 'excluded'):
      imagery features from imagery_features(); 'wc' WorldCover; 'osm_family'
      (soft WorldCover-like family from OSM polygons, 0 none); 'osm_class'
      (hard class index + 1, 0 none); 'landuse' (LU_* codes); 'priors' dict of
      0..1 arrays (grass, soil, sand, gravel, rock, snow, forest, concrete,
      asphalt); 'slope' degrees; 'canopy' metres.
    """
    excluded = np.asarray(F['excluded'], bool)
    shape = excluded.shape
    fam = _arr(F, 'wc', shape, np.uint8).copy()
    of = F.get('osm_family')
    if of is not None:
        fam = np.where(of > 0, of, fam)
    priors = F.get('priors') or {}
    slope = _arr(F, 'slope', shape)
    lu = _arr(F, 'landuse', shape, np.uint8)
    cold = snow_context or biome in ('arctic_tundra', 'alpine')
    arid = biome == 'arid_desert'
    dry = biome in ('arid_desert', 'tropical_savanna', 'mediterranean')

    canopy = F.get('canopy')
    if canopy is not None:
        # Valid canopy height (NaN = no data) beats 10 m WorldCover tree cells:
        # mapped tree cover with a measured open canopy is open ground.
        with np.errstate(invalid='ignore'):
            fam[(fam == WC_TREE) & (canopy < 1.5)] = WC_GRASS
    lab = np.full(shape, C['soil'], np.uint8)
    # 1. prior-only baseline from cover family
    lab[fam == WC_TREE] = C['forest_floor']
    lab[fam == WC_SHRUB] = C['dry_grass']
    lab[fam == WC_GRASS] = C['dry_grass'] if dry else C['grass']
    lab[fam == WC_CROP] = C['crop_green']
    lab[fam == WC_BUILT] = C['concrete']
    lab[fam == WC_BARE] = C['sand'] if arid else C['soil']
    lab[fam == WC_SNOW] = C['snow_ice']
    lab[np.isin(fam, (WC_WATER, WC_WETLAND, WC_MANGROVE))] = C['mud_wetland']
    lab[fam == WC_MOSS] = C['dry_grass']
    lab[fam == FAM_ROCKY] = C['rock']
    # 2. existing soft-mask priors (natural/forest priority last)
    for key, cls in (('grass', 'grass'), ('soil', 'soil'), ('sand', 'sand'), ('gravel', 'gravel'),
                     ('concrete', 'concrete'), ('asphalt', 'asphalt'), ('forest', 'forest_floor'),
                     ('rock', 'rock'), ('snow', 'snow_ice')):
        p = priors.get(key)
        if p is not None:
            lab[p > 0.5] = C[cls]
    natural_fam = np.isin(fam, (0, WC_TREE, WC_SHRUB, WC_GRASS, WC_MOSS, WC_BARE, FAM_ROCKY))
    if canopy is not None:
        with np.errstate(invalid='ignore'):
            lab[(canopy >= 3.0) & natural_fam] = C['forest_floor']
    p_rock = priors.get('rock')
    p_snow = priors.get('snow')
    p_sand = priors.get('sand')
    water_like = np.zeros(shape, bool)

    if F.get('Y') is not None:
        Y, sat, warm, tex, vari = F['Y'], F['sat'], F['warm'], F['tex'], F['vari']
        vegp, lush, sparse = F['vegp'], F['lush'], F['sparse']
        veg = vegp >= 0.5
        forest_px = lab == C['forest_floor']
        # vegetation outside forest: green vs dry
        open_veg = veg & ~forest_px
        lab[open_veg & lush] = C['grass']
        lab[open_veg & ~lush] = C['dry_grass']
        grassy_fam = np.isin(fam, (WC_SHRUB, WC_GRASS, WC_CROP, WC_MOSS, 0)) | (np.isin(fam, (WC_BARE, FAM_ROCKY)) & (vari > 0.0))
        lab[~veg & sparse & grassy_fam & ~forest_px] = C['dry_grass']
        bare = ~veg & ~(sparse & grassy_fam)
        # clearings / bare ground under forest family
        lab[forest_px & ~veg & (vegp < 0.1) & (Y > 0.15)] = C['soil']
        lab[bare & ~forest_px & np.isin(fam, (WC_SHRUB, WC_GRASS, WC_CROP, WC_MOSS))] = C['soil']
        # urban impervious
        urban = bare & (fam == WC_BUILT)
        lab[urban & (Y < 0.12)] = C['asphalt']
        lab[urban & (Y >= 0.12)] = C['concrete']
        lab[urban & (warm > 0.12) & (sat > 0.28) & (Y >= 0.06)] = C['soil']
        # natural bare ground: sand / rock / gravel / soil
        rocky = fam == FAM_ROCKY
        nat = bare & ~forest_px & np.isin(fam, (WC_BARE, 0, WC_WATER, WC_SNOW, FAM_ROCKY, FAM_GLACIER))
        lab[nat] = np.where(rocky[nat], C['rock'], C['soil'])
        # pale-but-only-slightly-warm ground is sand only where cover says bare
        # (unknown-cover pale ground is usually tilled soil, caliche or dust)
        sand = nat & (((warm > 0.06) & (Y > 0.22) & (tex < 0.12))
                      | ((warm > 0.02) & (Y > 0.28) & (tex < 0.15) & np.isin(fam, (WC_BARE, WC_WATER)))
                      | (arid & (Y > 0.15) & (warm > 0.03)))
        lab[sand] = C['sand']
        river = F.get('near_river')
        if river is not None:
            # pale unvegetated ground beside mapped rivers/lakes = gravel bars
            lab[bare & river & (Y > 0.12) & ~forest_px & (fam != WC_BUILT)] = C['gravel']
        coast = F.get('near_coast')
        if coast is not None:
            if F.get('coral'):
                # tropical beaches: white coral sand is bright but barely warm
                lab[bare & coast & (Y > 0.25) & (sat < 0.3) & ~forest_px & (fam != WC_BUILT)] = C['sand']
            # bright, warm, unvegetated ground beside mapped water = beach sand
            lab[bare & coast & (Y > 0.15) & (warm > 0.02) & ~forest_px & (fam != WC_BUILT)] = C['sand']
        if p_sand is not None:
            lab[bare & (p_sand > 0.5)] = C['sand']
        if cold:
            lab[nat & (sat < 0.14) & (Y >= 0.06)] = C['gravel']
        # dark unsaturated ground is rock only on mapped bare/rocky/snow cover
        # (on unknown cover it is usually wet or freshly tilled soil)
        rockish = nat & ((((Y < 0.07) & (sat < 0.25)) & np.isin(fam, (WC_BARE, FAM_ROCKY, WC_SNOW))) | (tex > 0.22))
        lab[rockish] = C['rock']
        if F.get('volcanic'):
            # volcanic scene: dark bare ground is lava/basalt, even when reddish
            lab[nat & (Y < 0.10)] = C['rock']
        # mapped rock/scree that imagery shows as smooth and pale = loose gravel/pumice/tephra
        lab[nat & rocky & (Y > 0.18) & (tex < 0.10)] = C['gravel']
        # snow: bright, unsaturated, cold context or snow prior / WorldCover snow
        snow_colour = snow_colour_mask(Y, sat, warm)
        lab[snow_colour & snow_support(F, fam, p_snow) & ~veg] = C['snow_ice']
        # steep bare -> rock
        lab[~veg & (slope >= 40) & ~np.isin(fam, (WC_BUILT,))] = C['rock']
        # glacier ice/firn (WorldCover 70 or OSM glacier): snow_ice regardless of
        # the blue>=red colour test (grey/blue ice); dark debris cover -> gravel
        # (rock where coarse/textured) over ice.
        glac = np.isin(fam, (WC_SNOW, FAM_GLACIER)) & ~veg
        lab[glac] = C['snow_ice']
        debris = glac & (Y < 0.12) & (sat < 0.35)
        lab[debris] = C['gravel']
        lab[debris & (tex > 0.15)] = C['rock']
        lab[bare & (slope >= 28) & (tex > 0.10) & np.isin(fam, (WC_BARE, 0, WC_MOSS, WC_SHRUB, FAM_ROCKY))] = C['rock']
        if p_rock is not None:
            lab[~veg & (p_rock > 0.5) & ~(lab == C['snow_ice']) & ~((Y > 0.18) & (tex < 0.08))] = C['rock']
        # wetlands
        wetf = np.isin(fam, (WC_WETLAND, WC_MANGROVE))
        lab[wetf & ~veg] = C['mud_wetland']
        lab[wetf & veg & lush] = C['grass']
        # unmapped water in WorldCover water cells
        ndvi = F.get('ndvi')
        if ndvi is not None:
            nv = F['nir_valid']
            water_like = (fam == WC_WATER) & ~veg & np.where(nv, ndvi < 0.02, (Y < 0.10) & (warm <= 0.0))
        else:
            water_like = (fam == WC_WATER) & ~veg & (Y < 0.10) & (warm <= 0.0)
        shallow = (fam == WC_WATER) & ~veg & (warm < -0.02) & (F['exg'] > -0.05) & (sat > 0.15)
        water_like = water_like | shallow  # clear turquoise reef/lagoon shallows remain water
        lab[(fam == WC_WATER) & ~water_like & bare & (Y > 0.15) & (warm > 0.02)] = C['sand']
    else:
        lab[(slope >= 40) & np.isin(fam, (WC_BARE, 0, WC_SNOW, WC_MOSS))] = C['rock']

    # 3. land use: crops / pasture (imagery decides green vs bare)
    if lu.any():
        veg_any = (F['vegp'] >= 0.35) if F.get('Y') is not None else np.ones(shape, bool)
        cropl = (lu == LU_CROP) & ~np.isin(lab, (C['asphalt'], C['concrete'], C['paving'], C['forest_floor'], C['rock'], C['snow_ice']))
        lab[cropl & veg_any] = C['crop_green']
        lab[cropl & ~veg_any] = C['crop_bare']
        past = (lu == LU_PASTURE) & np.isin(lab, (C['grass'], C['dry_grass'], C['soil'], C['crop_green'], C['crop_bare']))
        lab[past] = C['pasture']
        lab[lu == LU_SPECIAL] = C['special']
    elif F.get('Y') is not None:
        # WorldCover cropland without OSM land use
        cropwc = fam == WC_CROP
        lab[cropwc & (F['vegp'] >= 0.35)] = C['crop_green']
        lab[cropwc & (F['vegp'] < 0.35)] = C['crop_bare']

    # 4. mapped hard surfaces win, then no-coverage
    oc = F.get('osm_class')
    if oc is not None:
        lab[oc > 0] = (oc[oc > 0] - 1).astype(np.uint8)
    lab[excluded | water_like] = EXCLUDED
    return lab


def volcanic_flag(fractions, rock_median_y=None, rock_warmth=None, bare_fraction=0.0):
    """Scene-level volcanic ground tag from imagery evidence: a large share of
    exposed rock/gravel whose clean median albedo is dark (basalt/lava/tephra
    ~0.04-0.10) or dark-reddish (oxidised scoria). Granite/limestone/sandstone
    exposures are brighter. No location list is used."""
    mineral = fractions.get('rock', 0) + fractions.get('gravel', 0)
    reasons = []
    if mineral < 0.25 or rock_median_y is None:
        return False, ['exposed rock+gravel %.0f%% (needs >= 25%% with clean rock pixels)' % (100 * mineral)]
    dark = rock_median_y < 0.10
    reddish_dark = rock_median_y < 0.14 and (rock_warmth or 0) > 0.08
    reasons.append('rock+gravel %.0f%%, clean rock median linear Y %.3f, warmth %.3f' % (100 * mineral, rock_median_y, rock_warmth or 0))
    if dark or reddish_dark:
        reasons.append('dark%s exposed rock -> basaltic/volcanic ground' % (' reddish' if reddish_dark and not dark else ''))
        return True, reasons
    reasons.append('rock too bright for basalt/lava')
    return False, reasons


def fill_flagged(labels, flagged, fallback=None, max_dist_px=12, keep=None):
    """Replace transient-flagged pixels by the nearest clean label; beyond
    max_dist_px use the prior-only fallback labels. `keep` pixels (mapped hard
    classes, exclusions) are never replaced."""
    flagged = np.asarray(flagged, bool).copy()
    if keep is not None:
        flagged &= ~keep
    flagged &= labels != EXCLUDED
    if not flagged.any():
        return labels.copy()
    source = flagged | (labels == EXCLUDED)
    if source.all():
        out = labels.copy()
        if fallback is not None:
            out[flagged] = fallback[flagged]
        return out
    dist, (ri, ci) = ndimage.distance_transform_edt(source, return_indices=True)
    out = labels.copy()
    out[flagged] = labels[ri[flagged], ci[flagged]]
    if fallback is not None:
        far = flagged & (dist > max_dist_px)
        out[far] = fallback[far]
    return out


def majority_smooth(labels, sigma_px=1.0, n=N_CLASSES):
    """Soft mode filter: argmax of gaussian-blurred one-hots (removes speckle)."""
    land = labels != EXCLUDED
    best = np.full(labels.shape, -1.0, np.float32)
    out = labels.copy()
    for k in np.unique(labels[land]):
        b = ndimage.gaussian_filter((labels == k).astype(np.float32), sigma_px, mode='nearest')
        better = b > best
        best[better] = b[better]
        out[better] = k
    out[~land] = EXCLUDED
    return out


def soft_weights(labels, sigma_px=1.2, n=N_CLASSES):
    """uint8 HxWxn soft weights; exact sum 255 on land, 0 on excluded pixels."""
    land = labels != EXCLUDED
    h, w = labels.shape
    out = np.zeros((h, w, n), np.uint8)
    if not land.any():
        return out
    den = ndimage.gaussian_filter(land.astype(np.float32), sigma_px, mode='nearest')
    den = np.maximum(den, 1e-6)
    for k in np.unique(labels[land]):
        num = ndimage.gaussian_filter((labels == k).astype(np.float32), sigma_px, mode='nearest')
        out[..., k] = np.rint(np.clip(num / den, 0, 1) * 255).astype(np.uint8)
    out[~land] = 0
    total = out.sum(-1, dtype=np.int32)
    kmax = out.argmax(-1)
    diff = np.where(land, 255 - total, 0)
    rr, cc = np.nonzero(diff)
    if len(rr):
        k = kmax[rr, cc]
        out[rr, cc, k] = np.clip(out[rr, cc, k].astype(np.int32) + diff[rr, cc], 0, 255).astype(np.uint8)
    # A pixel whose own class got blurred below others can still mismatch if
    # clipping occurred; force any residual onto its own label.
    total = out.sum(-1, dtype=np.int32)
    bad = land & (total != 255)
    if bad.any():
        rr, cc = np.nonzero(bad)
        out[rr, cc] = 0
        out[rr, cc, labels[rr, cc]] = 255
    return out


def pack_weights(w):
    """HxWx16 -> four HxWx4 RGBA arrays (weights0..3)."""
    return [np.ascontiguousarray(w[..., 4 * k:4 * k + 4]) for k in range(w.shape[-1] // 4)]


def class_fractions(w):
    land = w.sum(-1, dtype=np.int32) > 0
    n = max(int(land.sum()), 1)
    tot = w.reshape(-1, w.shape[-1]).sum(0, dtype=np.float64) / 255.0
    return {CLASSES[k]: round(float(tot[k] / n), 5) for k in range(w.shape[-1])}, float(land.mean())


def colour_map(labels):
    out = np.empty(labels.shape + (3,), np.uint8)
    out[:] = NO_COVERAGE_COLOUR
    land = labels != EXCLUDED
    out[land] = CLASS_COLOURS[labels[land]]
    return out


# ------------------------------------------------------------------- tint
def target_albedo(name, observed_median):
    nominal, lo, hi = TARGET_ALBEDO[name]
    e = RELATIVE_BRIGHTNESS_EXPONENT.get(name)
    if e and observed_median and observed_median > 0:
        # Keep part of the class's relative brightness (pale caliche vs dark
        # humus) around a nominal reference observation of the same albedo.
        return float(np.clip(nominal * (observed_median / nominal) ** e, lo, hi))
    return float(nominal)


def clean_mask(flags, excluded_for_tint):
    """Pixels usable as albedo evidence: no shadow/vehicle/glint flag and not
    within the building/water/vehicle exclusion."""
    return ((np.asarray(flags) & (7 | 16)) == 0) & ~np.asarray(excluded_for_tint, bool)  # 16 = cloud suspect


def push_pull_fill(img, valid):
    """Smoothly fill invalid pixels from valid ones (pyramid push-pull), so
    no-coverage areas (water, roofs) get a soft neighbour colour, not streaks."""
    img = np.asarray(img, np.float32)
    w = valid.astype(np.float32)
    levels = []
    cur_i, cur_w = img * w[..., None], w
    while min(cur_w.shape) > 1:
        levels.append((cur_i, cur_w))
        h2, w2 = (cur_w.shape[0] + 1) // 2, (cur_w.shape[1] + 1) // 2
        pi = np.pad(cur_i, ((0, h2 * 2 - cur_w.shape[0]), (0, w2 * 2 - cur_w.shape[1]), (0, 0)), mode='edge')
        pw = np.pad(cur_w, ((0, h2 * 2 - cur_w.shape[0]), (0, w2 * 2 - cur_w.shape[1])), mode='edge')
        cur_i = pi.reshape(h2, 2, w2, 2, -1).sum((1, 3))
        cur_w = pw.reshape(h2, 2, w2, 2).sum((1, 3))
    filled = cur_i / np.maximum(cur_w, 1e-6)[..., None]
    for li, lw in reversed(levels):
        up = np.repeat(np.repeat(filled, 2, 0), 2, 1)[:lw.shape[0], :lw.shape[1]]
        up = ndimage.uniform_filter(up, size=(3, 3, 1), mode='nearest')
        a = np.clip(lw, 0, 1)[..., None]
        filled = a * (li / np.maximum(lw, 1e-6)[..., None]) + (1 - a) * up
    return np.where(valid[..., None], img, filled)


# ------------------------------------------------- OSM-first, edge-aware
# Related variants an OSM category may blend between (imagery chooses soft
# weights inside a polygon, never an unrelated class). First = default.
FAMILY = {
    'grass': ('grass', 'dry_grass', 'pasture'), 'dry_grass': ('dry_grass', 'grass', 'soil'),
    'pasture': ('pasture', 'grass', 'dry_grass'), 'forest_floor': ('forest_floor',),
    'soil': ('soil', 'crop_bare', 'gravel'), 'sand': ('sand', 'gravel'), 'rock': ('rock', 'gravel', 'snow_ice', 'dry_grass'),  # mapped scree/bare rock holds snow patches and alpine turf
    'snow_ice': ('snow_ice', 'gravel', 'rock'), 'gravel': ('gravel', 'sand', 'soil'), 'asphalt': ('asphalt', 'concrete'),
    'concrete': ('concrete', 'paving'), 'paving': ('paving', 'concrete'), 'mud_wetland': ('mud_wetland', 'grass'),
    'crop_green': ('crop_green', 'crop_bare'), 'crop_bare': ('crop_bare', 'crop_green'), 'special': ('special',)}
# Tan prior for dry sand (linear RGB / luminance): ~ (0.47, 0.37, 0.25) at Y 0.38
SAND_TAN_CHROMA = (np.array([0.47, 0.37, 0.25], np.float32) /
                   (0.47 * 0.2126 + 0.37 * 0.7152 + 0.25 * 0.0722)).astype(np.float32)
SAND_TAN_WARMTH = float(SAND_TAN_CHROMA[0] - SAND_TAN_CHROMA[2]) * 0.6
# White coral sand: near-neutral, faintly warm cream (linear ~ (0.62, 0.60, 0.54))
SAND_CORAL_CHROMA = (np.array([0.62, 0.60, 0.54], np.float32) /
                     (0.62 * 0.2126 + 0.60 * 0.7152 + 0.54 * 0.0722)).astype(np.float32)
# Bright pale ground behind saturated imagery (clay/salt pan, playa, white sand): warm off-white, albedo ~0.5
CLIPPED_GROUND_LINEAR = np.array([0.54, 0.50, 0.42], np.float32)
SCENE_SPECIALS = ('paddy', 'vineyard', 'orchard', 'tea_plantation', 'palm_plantation', 'salt_pan', 'quarry', 'golf',
                  'airfield', 'mangrove', 'bog', 'tundra')
PAVED = ('asphalt', 'concrete', 'paving')
VEGETATED_CATEGORIES = ('grass', 'pasture', 'crop_green', 'dry_grass')
MINERAL_CATEGORIES = ('sand', 'soil', 'gravel')


def polygon_overrides(poly_ids, poly_cats, clean, vegp, Y, warm, min_px=30, threshold=0.7):
    """Imagery override of an OSM polygon's managed category when evidence
    strongly contradicts the tag: >= 70% of its clean pixels unvegetated,
    bright and warm -> mineral class (sand if pale and warm, else soil); or a
    mineral-tagged polygon >= 70% vegetated -> grass. Returns new categories
    and a list of override records."""
    cats = poly_cats.copy()
    records = []
    n = len(poly_cats)
    if n <= 1:
        return cats, records
    ids = np.where(clean, poly_ids, 0).ravel()
    tot = np.bincount(ids, minlength=n).astype(float)
    bare = (vegp < 0.2) & (Y > 0.12) & (warm > 0.02)
    sandy = bare & (Y > 0.22) & (warm > 0.03)
    veg = vegp >= 0.5
    nb = np.bincount(ids, weights=bare.ravel(), minlength=n)
    ns = np.bincount(ids, weights=sandy.ravel(), minlength=n)
    nv = np.bincount(ids, weights=veg.ravel(), minlength=n)
    for pid in range(1, n):
        if tot[pid] < min_px or cats[pid] == EXCLUDED:
            continue
        name = CLASSES[cats[pid]]
        if name in VEGETATED_CATEGORIES and nb[pid] / tot[pid] >= threshold:
            new = 'sand' if ns[pid] / max(nb[pid], 1) >= 0.5 else 'soil'
        elif name in MINERAL_CATEGORIES and nv[pid] / tot[pid] >= threshold:
            new = 'grass'
        else:
            continue
        cats[pid] = C[new]
        records.append({'polygon': int(pid), 'osm_category': name, 'imagery_category': new,
                        'clean_pixels': int(tot[pid]), 'bare_fraction': round(float(nb[pid] / tot[pid]), 3),
                        'vegetated_fraction': round(float(nv[pid] / tot[pid]), 3)})
    return cats, records


def flatten_paved_heights(heights, paved, keep_out, node_spacing_m, window_m=21.0, max_delta_m=2.5, feather_m=2.0):
    """Robust local plane for paved areas: replace node heights by a median
    of the surrounding ~window (median of a planar ramp is the ramp value, so
    real slopes are preserved; isolated bumps/rubble are removed). Changes are
    bounded to +-max_delta, feathered over ~feather_m and zero where keep_out
    (near water/coast). Returns (new_heights, alpha mask 0..1, delta)."""
    h = np.asarray(heights, np.float64)
    size = max(3, int(round(window_m / node_spacing_m)) | 1)
    target = ndimage.median_filter(h, size=size, mode='nearest')
    delta = np.clip(target - h, -max_delta_m, max_delta_m)
    alpha = ndimage.gaussian_filter(paved.astype(np.float64), max(0.5, feather_m / node_spacing_m))
    alpha = np.clip(alpha * 2, 0, 1) * ndimage.binary_dilation(paved, iterations=max(1, int(round(feather_m / node_spacing_m))))
    alpha[keep_out] = 0
    d = delta * alpha
    return h + d, alpha, d


# Managed/agricultural/paved categories read as one coherent colour per
# polygon; natural cover (forest, rock, scrub, wetland, snow) keeps its
# imagery structure (edge-aware 2 m low-pass), only bounded by the polygon.
COHERENT_CATEGORIES = {'grass', 'pasture', 'crop_green', 'crop_bare', 'special', 'concrete', 'paving', 'asphalt',
                       'gravel', 'sand', 'soil'}
SOFT_FAMILY_DEFAULT = {FAM_GLACIER: 'snow_ice', WC_TREE: 'forest_floor', WC_SHRUB: 'dry_grass', WC_GRASS: 'grass', WC_CROP: 'crop_green',
                       WC_WETLAND: 'mud_wetland', FAM_ROCKY: 'rock'}


def polygon_category(hard, soft, landuse_code):
    """One category (default class) per OSM polygon, or None."""
    if landuse_code == LU_SPECIAL:
        return 'special'
    if landuse_code == LU_PASTURE:
        return 'pasture'
    if landuse_code == LU_CROP:
        return 'crop_green'
    if hard and hard != 'EXCLUDE':
        return hard
    if soft:
        return SOFT_FAMILY_DEFAULT.get(soft)
    return None


def constrain_to_polygons(labels, poly_ids, poly_category):
    """Inside each polygon keep imagery labels only if they belong to the
    polygon category's family; anything else becomes the category default.
    poly_category: array (n+1,) of class indices (255 for id 0 / none)."""
    out = labels.copy()
    inside = (poly_ids > 0) & (labels != EXCLUDED)
    if not inside.any():
        return out
    allowed = np.zeros((len(poly_category), N_CLASSES), bool)
    for pid, cls in enumerate(poly_category):
        if cls != EXCLUDED:
            for name in FAMILY[CLASSES[cls]]:
                allowed[pid, C[name]] = True
    pid = poly_ids[inside]
    lab = labels[inside]
    ok = allowed[pid, np.minimum(lab, N_CLASSES - 1)] & (lab < N_CLASSES)
    lab = np.where(ok, lab, poly_category[pid]).astype(np.uint8)
    out[inside] = lab
    return out


def segment_filter(x, seg, sigma_px, iterations=3):
    """Edge-aware smoothing: recursive (domain-transform style) exponential
    filter whose propagation stops wherever `seg` changes. Sums/convex
    combinations are preserved inside a segment; nothing crosses an edge.
    x: HxWxC float32 (copied), seg: HxW integer labels; sigma in pixels."""
    x = np.array(x, dtype=np.float32, copy=True)
    if x.ndim == 2:
        x = x[..., None]
    if sigma_px <= 0:
        return x
    H, W = seg.shape
    bh = (seg[:, 1:] == seg[:, :-1])   # H x W-1 : may propagate horizontally
    bv = (seg[1:, :] == seg[:-1, :])   # H-1 x W
    n = iterations
    for i in range(n):
        s = sigma_px * math.sqrt(3) * 2 ** (n - i - 1) / math.sqrt(4 ** n - 1)
        a = math.exp(-math.sqrt(2) / max(s, 1e-3))
        # horizontal: work on W x H x C for contiguous column slices
        xt = np.ascontiguousarray(x.transpose(1, 0, 2))
        ah = (a * bh.T).astype(np.float32)[..., None]  # (W-1) x H x 1
        for j in range(1, W):
            xt[j] += ah[j - 1] * (xt[j - 1] - xt[j])
        for j in range(W - 2, -1, -1):
            xt[j] += ah[j] * (xt[j + 1] - xt[j])
        x = np.ascontiguousarray(xt.transpose(1, 0, 2))
        av = (a * bv).astype(np.float32)[..., None]
        for r in range(1, H):
            x[r] += av[r - 1] * (x[r - 1] - x[r])
        for r in range(H - 2, -1, -1):
            x[r] += av[r] * (x[r + 1] - x[r])
    return x


def guided_filter(x, guide, sigma_s_px, sigma_r, iterations=3):
    """Domain-transform recursive filter guided by a continuous image: the
    per-step decay is a^(1 + sigma_s/sigma_r * |d guide|), so smoothing runs
    along fields and stops at imagery edges (field boundaries, hedges)."""
    x = np.array(x, dtype=np.float32, copy=True)
    if x.ndim == 2:
        x = x[..., None]
    g = np.asarray(guide, np.float32)
    H, W = g.shape
    dh = 1 + sigma_s_px / sigma_r * np.abs(np.diff(g, axis=1))  # H x W-1
    dv = 1 + sigma_s_px / sigma_r * np.abs(np.diff(g, axis=0))  # H-1 x W
    n = iterations
    for i in range(n):
        s = sigma_s_px * math.sqrt(3) * 2 ** (n - i - 1) / math.sqrt(4 ** n - 1)
        a = math.exp(-math.sqrt(2) / max(s, 1e-3))
        ah = (a ** dh).T.astype(np.float32)[..., None]
        xt = np.ascontiguousarray(x.transpose(1, 0, 2))
        for j in range(1, W):
            xt[j] += ah[j - 1] * (xt[j - 1] - xt[j])
        for j in range(W - 2, -1, -1):
            xt[j] += ah[j] * (xt[j + 1] - xt[j])
        x = np.ascontiguousarray(xt.transpose(1, 0, 2))
        av = (a ** dv).astype(np.float32)[..., None]
        for r in range(1, H):
            x[r] += av[r - 1] * (x[r - 1] - x[r])
        for r in range(H - 2, -1, -1):
            x[r] += av[r] * (x[r + 1] - x[r])
    return x


def snap_categorical(codes, guide, sigma_s_px, sigma_r=0.15, max_codes=12):
    """Snap a coarse categorical raster (e.g. 30 m CDL) to imagery edges:
    guided smoothing of its one-hot channels, then argmax. Rare codes keep
    their original pixels."""
    vals, counts = np.unique(codes, return_counts=True)
    keep = vals[np.argsort(-counts)][:max_codes]
    onehot = np.stack([(codes == v).astype(np.float32) for v in keep], -1)
    sm = guided_filter(onehot, guide, sigma_s_px, sigma_r)
    out = keep[sm.argmax(-1)].astype(codes.dtype)
    rare = ~np.isin(codes, keep)
    out[rare] = codes[rare]
    return out


def categorical_fields(codes, mask, min_px=50):
    """Connected components of equal codes inside mask -> field ids (int32,
    0 = none) and the code of each field (array indexed by id)."""
    ids = np.zeros(codes.shape, np.int32)
    field_codes = [0]
    nxt = 1
    for v in np.unique(codes[mask]):
        lab, n = ndimage.label(mask & (codes == v))
        if not n:
            continue
        sizes = ndimage.sum(np.ones_like(lab), lab, np.arange(1, n + 1))
        big = np.zeros(n + 1, bool)
        big[1:] = sizes >= min_px
        remap = np.zeros(n + 1, np.int32)
        remap[big] = np.arange(nxt, nxt + int(big.sum()))
        sel = big[lab]
        ids[sel] = remap[lab[sel]]
        field_codes += [int(v)] * int(big.sum())
        nxt += int(big.sum())
    return ids, np.asarray(field_codes)


def soft_weights_segmented(labels, seg, poly_mask, sigma_poly_px, sigma_bg_px=1.2, n=N_CLASSES):
    """uint8 HxWxn weights: within OSM polygons smoothed with sigma_poly
    (soft blends of family variants, no speckle, crisp at polygon edges);
    unmapped ground smoothed with sigma_bg (classic 1-2 px soft edges, but
    still not across polygon/road boundaries). Sum 255 on land, 0 excluded."""
    land = labels != EXCLUDED
    h, w = labels.shape
    present = [int(k) for k in np.unique(labels[land])]
    out = np.zeros((h, w, n), np.uint8)
    if not present:
        return out
    onehot = np.stack([(labels == k).astype(np.float32) for k in present], -1)
    seg2 = np.where(land, seg, -1)
    fp = segment_filter(onehot, seg2, sigma_poly_px) if poly_mask.any() else onehot
    fb = segment_filter(onehot, seg2, sigma_bg_px)
    f = np.where(poly_mask[..., None], fp, fb)
    f /= np.maximum(f.sum(-1, keepdims=True), 1e-6)
    for i, k in enumerate(present):
        out[..., k] = np.rint(np.clip(f[..., i], 0, 1) * 255).astype(np.uint8)
    out[~land] = 0
    total = out.sum(-1, dtype=np.int32)
    kmax = out.argmax(-1)
    diff = np.where(land, 255 - total, 0)
    rr, cc = np.nonzero(diff)
    if len(rr):
        k = kmax[rr, cc]
        out[rr, cc, k] = np.clip(out[rr, cc, k].astype(np.int32) + diff[rr, cc], 0, 255).astype(np.uint8)
    bad = land & (out.sum(-1, dtype=np.int32) != 255)
    if bad.any():
        rr, cc = np.nonzero(bad)
        out[rr, cc] = 0
        out[rr, cc, labels[rr, cc]] = 255
    return out


def chroma_clean(col, seg, labels, ref_rgb, ref_mask, spacing_m, sigma_m=2.0, pct=(5, 95)):
    """Ground colour without sensor / inpainting chroma noise: luminance stays per pixel (the imagery's own resolution);
    chromaticity (r, g, b / sum) is an edge-aware ~sigma_m low-pass inside each segment, then bounded per class to the
    pct range of that class's own clean imagery evidence. Shadow-edge, crown-edge and fill pixels lifted toward the class
    albedo turned lilac / pink / mint blotches; a class's ground never takes a hue its clean pixels do not show."""
    col = np.asarray(col, np.float32)
    lum0 = luminance(col)
    s = np.maximum(col.sum(-1, keepdims=True), 1e-6)
    ch = col / s
    sm = segment_filter(np.concatenate([ch, np.ones_like(ch[..., :1])], -1), seg, max(sigma_m / spacing_m, 0.5))
    ch = np.where(sm[..., 3:] > 1e-4, sm[..., :3] / np.maximum(sm[..., 3:], 1e-6), ch)
    rs = np.maximum(ref_rgb.sum(-1, keepdims=True), 1e-6)
    rch = ref_rgb / rs
    lo = np.zeros((N_CLASSES + 1, 3), np.float32); hi = np.ones((N_CLASSES + 1, 3), np.float32)
    for k in range(N_CLASSES):
        m = ref_mask & (labels == k)
        if m.sum() >= 200:
            v = rch[m]
            lo[k], hi[k] = np.percentile(v, pct[0], axis=0), np.percentile(v, pct[1], axis=0)
    lab = np.minimum(labels, N_CLASSES)
    ch = np.clip(ch, lo[lab], hi[lab])
    ch = ch / np.maximum(ch.sum(-1, keepdims=True), 1e-6)
    out = ch * s
    out *= (lum0 / np.maximum(luminance(out), 1e-6))[..., None]
    return out.astype(np.float32)


def build_tint(rgb_lin, weights, labels, clean, spacing_m, seg=None, poly_mask=None, sigma_m=2.0,
               poly_sigma_m=15.0, tint_spacing_m=2.0, neutral_classes=(), poly_variation=0.5, sand_variant=None,
               calib_smooth_m=20.0, chroma_sigma_m=0.0):
    """Calibrated, edge-aware far-field/base tint.

    1. Evidence = CLEAN pixels only (shadows, vehicles, glint, cloud, building
       lean buffers and water removed).
    2. Segments = OSM polygons (and roads) where mapped, otherwise class
       regions: colour never mixes across a segment edge.
    3. Unmapped ground: normalized edge-aware low-pass (sigma ~2 m, i.e. a
       2-5 m low-pass). OSM polygons: polygon median colour times a
       compressed (power `poly_variation`) ~15 m low-frequency variation, so a
       field reads as one coherent colour with natural variation.
    4. Holes (no clean evidence) fill from the same segment (wider filter,
       then segment mean), then the class median, then push-pull.
    5. Each class is scaled toward a plausible target albedo with a
       compressed gain (power 0.6, clipped 0.4..2), so the median keeps mostly
       the imagery's brightness; hue is kept from imagery. Per-pixel gain is the
       weight-blended (geometric) class gain.
    Returns (rgba uint8 at tint resolution, calibration, factor, raw rgba
    without edge-aware/polygon smoothing for comparison).
    """
    H, W = labels.shape
    land = labels != EXCLUDED
    if seg is None:
        seg = np.where(land, 1_000_000 + labels.astype(np.int64), -1)
    if poly_mask is None:
        poly_mask = np.zeros((H, W), bool)
    seg = np.where(land, seg, -1).astype(np.int64)
    Y = luminance(rgb_lin)
    cleanf = (clean & land).astype(np.float32)
    calib, gains = {}, np.ones(N_CLASSES, np.float32)
    class_med = {}
    for k in range(N_CLASSES):
        wk = weights[..., k]
        if not wk.any():
            continue
        name = CLASSES[k]
        cls_clean = clean & (labels == k)
        n_clean = int(cls_clean.sum())
        obs = float(np.median(Y[cls_clean])) if n_clean >= 20 else None
        if obs is not None:
            class_med[k] = np.median(rgb_lin[cls_clean], axis=0)
        tgt = target_albedo(name, obs)
        if obs is None:
            near = rgb_lin[(labels == k)]
            obs_fb = float(np.median(luminance(near))) if len(near) else float(np.median(Y))
            gain = tgt / max(obs_fb, 1e-4)
        else:
            gain = tgt / max(obs, 1e-4)
        # Compressed (power 0.6 in log space): colour stays mainly the imagery's. Full gains turned dark sawgrass lime
        # (x2.8) and pale marl prairie grey (x0.43) at Big Cypress.
        gain = float(np.clip(gain, 0.05, 8.0)) ** 0.6
        gains[k] = float(np.clip(gain, 0.4, 2.0))
        calib[name] = {'clean_pixels': n_clean, 'observed_median_linear_y': None if obs is None else round(obs, 4),
                       'observed_median_linear_rgb': None if obs is None else [round(float(v), 5) for v in class_med[k]],
                       'target_albedo': round(tgt, 4), 'gain': round(float(gains[k]), 4),
                       'evidence': 'clean_class_pixels' if obs is not None else 'fallback_same_class_pixels',
                       'hue': 'imagery' if name not in neutral_classes else '30% imagery, 70% neutral (sub-resolution mapped surface)'}
    s_small = max(sigma_m / spacing_m, 0.5)
    stack = np.concatenate([rgb_lin * cleanf[..., None], cleanf[..., None]], -1)
    small = segment_filter(stack, seg, s_small)
    wide = segment_filter(stack, seg, s_small * 6)
    lp = small[..., :3] / np.maximum(small[..., 3:], 1e-6)
    lpw = wide[..., :3] / np.maximum(wide[..., 3:], 1e-6)
    ok_s = small[..., 3] > 0.05
    ok_w = wide[..., 3] > 0.01
    # segment mean of clean pixels (fallback) via bincount on compact ids
    uniq, inv = np.unique(seg, return_inverse=True)
    inv = inv.reshape(H, W)
    cnt = np.bincount(inv.ravel(), weights=cleanf.ravel(), minlength=len(uniq))
    seg_mean = np.stack([np.bincount(inv.ravel(), weights=(rgb_lin[..., c] * cleanf).ravel(), minlength=len(uniq))
                         for c in range(3)], -1) / np.maximum(cnt, 1e-6)[:, None]
    seg_ok = cnt > 3
    class_fb = np.tile(np.median(rgb_lin[clean], axis=0) if clean.any() else np.median(rgb_lin.reshape(-1, 3), axis=0),
                       (N_CLASSES + 1, 1)).astype(np.float32)
    for k, m in class_med.items():
        class_fb[k] = m
    lab_c = np.minimum(labels, N_CLASSES)
    fb = np.where(seg_ok[inv][..., None], seg_mean[inv], class_fb[lab_c])
    holes = ~ok_s & ~ok_w & land & ~poly_mask
    if holes.any() and ok_s.any():
        # Large unmapped holes (cloud/snow-patch fills in Sentinel composites): a class-region segment spans the whole
        # scene, so its mean paints a flat blob with a hard edge. Interpolate the surrounding clean low-pass instead
        # (smooth, local colour); mapped polygons keep their own polygon mean.
        # The fill comes from the same class's evidence: tree-crown holes in forest floor next to bright scree took the
        # scree's colour from a class-blind fill (Melakwa forest floor 0.10 -> 0.18 albedo). Classes with too little
        # evidence of their own keep the class fallback.
        for k in np.unique(labels[holes]):
            if k >= N_CLASSES:
                continue
            hk = holes & (labels == k); ok_k = ok_s & (labels == k)
            if ok_k.sum() >= 200:
                pp = push_pull_fill(np.where(ok_k[..., None], lp, 0), ok_k)
                fb = np.where(hk[..., None], pp, fb)
    raw = np.where(ok_s[..., None], lp, np.where(ok_w[..., None], lpw, fb))
    # Confidence that the colour is this ground's own colour: direct clean
    # support ~1; filled from the same segment within ~12 m 0.7; segment mean
    # 0.55; class/global fallback 0.3.
    conf = np.where(ok_s, np.clip(0.4 + small[..., 3], 0, 1), np.where(ok_w, 0.7, np.where(seg_ok[inv], 0.55, 0.3)))
    smooth = raw
    if poly_mask.any():
        # per-polygon median-ish colour (clean mean) x compressed low frequency
        big = segment_filter(stack, seg, max(poly_sigma_m / spacing_m, 1.0))
        lpb = big[..., :3] / np.maximum(big[..., 3:], 1e-6)
        okb = big[..., 3] > 0.01
        base = np.where(seg_ok[inv][..., None], seg_mean[inv], raw)
        lpb = np.where(okb[..., None], lpb, base)
        var = np.clip(lpb / np.maximum(base, 1e-5), 0.25, 4.0) ** poly_variation
        poly_col = base * var
        smooth = np.where(poly_mask[..., None], poly_col, raw)
    # calibration: weight-blended geometric gain per pixel
    wf = weights.astype(np.float32) / 255.0
    lg = np.log(gains)[None, None, :]
    gain_px = np.exp((wf * lg).sum(-1) / np.maximum(wf.sum(-1), 1e-6))

    sand_w = wf[..., C['sand']]

    tgt_arr = np.array([calib[CLASSES[k]]['target_albedo'] if CLASSES[k] in calib else TARGET_ALBEDO[CLASSES[k]][0]
                        for k in range(N_CLASSES)], np.float32)
    tgt_px = (wf * tgt_arr[None, None, :]).sum(-1) / np.maximum(wf.sum(-1), 1e-6)
    # Fraction of saturated near-white evidence per pixel (brightest channel clipped and the others near it: a red
    # dune clipped only in R still carries its hue), at the low-pass scale.
    clipped = (rgb_lin.max(-1) >= 0.95) & (rgb_lin.min(-1) >= 0.80) & clean & land
    clip_w = np.zeros((H, W), np.float32)
    if clipped.mean() > 0.01:
        snowish = wf[..., C['snow_ice']] + wf[..., C['mud_wetland']] + (wf * np.isin(np.arange(N_CLASSES), [C[n] for n in PAVED])[None, None, :]).sum(-1)
        cf = clean & land
        clip_w = (ndimage.gaussian_filter(clipped.astype(np.float32), s_small * 2) /
                  np.maximum(ndimage.gaussian_filter(cf.astype(np.float32), s_small * 2), 1e-4))
        clip_w = np.clip(clip_w, 0, 1) * np.clip(1.0 - snowish / np.maximum(wf.sum(-1), 1e-6), 0, 1) * land
    if calib_smooth_m > 0 and land.any():
        # The class calibration is a sensor-to-albedo correction, not a class colour: where one continuous surface
        # (a white pan, a prairie) carries two class labels, a per-pixel class gain paints a hard seam the imagery does
        # not have. Blend the gain/target/sand-prior fields over ~calib_smooth_m (land only) so colour stays the imagery's.
        # Mapped hard surfaces (roads, paving) keep their own sharp calibration and do not bleed into the ground.
        sg = max(1.0, calib_smooth_m / spacing_m)
        hard = np.zeros(N_CLASSES, np.float32)
        for nme in PAVED:
            hard[C[nme]] = 1
        soft_land = land & ((wf * hard[None, None, :]).sum(-1) < 0.5 * np.maximum(wf.sum(-1), 1e-6))
        lf = soft_land.astype(np.float32)
        nrm = np.maximum(ndimage.gaussian_filter(lf, sg), 1e-4)
        sm = lambda a: np.where(soft_land, ndimage.gaussian_filter(a * lf, sg) / nrm, a)
        gain_px = np.exp(sm(np.log(np.maximum(gain_px, 1e-4))))
        tgt_px = sm(tgt_px)
        sand_w = sm(sand_w)

    def finish(col):
        col = col * gain_px[..., None]
        # A pixel whose colour is far brighter/darker than its class target
        # (unmapped roof, cloud, glare, deep shadow) cannot be ground albedo:
        # clamp its luminance to [0.45, 1.8] x target, keeping hue.
        lum = luminance(col)
        lo, hi = 0.45 * tgt_px, 1.8 * tgt_px
        scale = np.where(lum > hi, hi / np.maximum(lum, 1e-6), np.where(lum < lo, lo / np.maximum(lum, 1e-6), 1.0))
        col = col * np.where(land, scale, 1.0)[..., None]
        if sand_w.any():
            # Dry sand reads tan, not white: where the imagery chroma is less
            # warm than a tan prior (clipped/hazy/white beaches), move halfway
            # toward the tan chromaticity at the same luminance.
            lum = luminance(col)[..., None]
            chroma = col / np.maximum(lum, 1e-5)
            warmth = chroma[..., 0] - chroma[..., 2]
            target = SAND_CORAL_CHROMA if sand_variant == 'coral' else SAND_TAN_CHROMA
            if sand_variant == 'coral':
                alpha = (0.5 * sand_w)[..., None]
            else:
                alpha = (0.5 * sand_w * (warmth < SAND_TAN_WARMTH) * (1.0 - clip_w))[..., None]
            col = (1 - alpha) * col + alpha * lum * target
        if clip_w.any():
            # Saturated sensor DN (extensive salt/clay pans, playas, white sand, chalk) say only 'brighter than the
            # sensor range': neither hue nor class albedo is observed, so every class there gets one bright pale-ground
            # colour (no seams where the same white surface carries two class labels).
            col = col + clip_w[..., None] * (CLIPPED_GROUND_LINEAR[None, None, :] - col)
        if neutral_classes:
            nm = np.zeros(N_CLASSES, np.float32)
            for nme in neutral_classes:
                nm[C[nme]] = 1
            frac = (wf * nm[None, None, :]).sum(-1)[..., None] * 0.7
            grey = luminance(col)[..., None]
            col = (1 - frac) * col + frac * grey
        # Bare ground, grass and paving are never blue: a blue cast is snow in shade, sky glint or haze in the
        # source imagery. Except on snow/ice and wetland, cap blue at the brighter of red/green (luminance kept).
        exempt = wf[..., C['snow_ice']] + wf[..., C['mud_wetland']]
        guard = np.clip(1.0 - exempt / np.maximum(wf.sum(-1), 1e-6), 0, 1) * land
        lum0 = luminance(col)[..., None]
        capped = col.copy(); capped[..., 2] = np.minimum(col[..., 2], 1.02 * np.maximum(col[..., 0], col[..., 1]))
        capped *= lum0 / np.maximum(luminance(capped)[..., None], 1e-6)
        col = col + guard[..., None] * (capped - col)
        col = np.where(land[..., None], col, 0)
        if land.any() and (~land).any():
            col = push_pull_fill(col, land)
        col = np.clip(col, 0, 0.95)
        f = max(1, int(tint_spacing_m / spacing_m + 1e-6))
        if f > 1:
            col = block_reduce(np.pad(col, ((0, (-H) % f), (0, (-W) % f), (0, 0)), mode='edge'), f)[0]
        rgba = np.zeros(col.shape[:2] + (4,), np.uint8)
        rgba[..., :3] = np.rint(linear_to_srgb(col) * 255).astype(np.uint8)
        return rgba, f
    if chroma_sigma_m > 0:
        smooth = chroma_clean(smooth, seg, labels, rgb_lin, clean & land, spacing_m, chroma_sigma_m)
    rgba, f = finish(smooth)
    rgba_raw, _ = finish(raw)
    c = np.where(land, conf, 0).astype(np.float32)
    if f > 1:
        c = block_reduce(np.pad(c, ((0, (-H) % f), (0, (-W) % f)), mode='edge'), f)[0]
    rgba[..., 3] = np.rint(np.clip(c, 0, 1) * 255).astype(np.uint8)
    rgba_raw[..., 3] = rgba[..., 3]
    return rgba, calib, f, rgba_raw


# --------------------------------------------------------------- land use
def season_state(month, latitude, biome):
    """Expected crop state for the scene date (month 1-12) and hemisphere."""
    m = month if latitude >= 0 else ((month + 5) % 12) + 1  # shift SH by 6 months
    if biome in ('tropical_rainforest', 'tropical_savanna') or abs(latitude) < 15:
        return 'green' if biome == 'tropical_rainforest' or m in (6, 7, 8, 9, 10, 11) else 'harvested', \
            'tropical: multiple/seasonal cycles; imagery state preferred'
    if biome == 'mediterranean':
        table = {1: 'green', 2: 'green', 3: 'green', 4: 'green', 5: 'ripe', 6: 'harvested', 7: 'harvested',
                 8: 'harvested', 9: 'bare', 10: 'bare', 11: 'green', 12: 'green'}
        return table[m], 'winter-sown cereal calendar (dry-summer)'
    if biome in ('arctic_tundra', 'boreal', 'alpine'):
        table = {6: 'green', 7: 'green', 8: 'ripe', 9: 'harvested'}
        return table.get(m, 'bare'), 'short-season calendar'
    table = {1: 'bare', 2: 'bare', 3: 'bare', 4: 'bare', 5: 'green', 6: 'green', 7: 'green', 8: 'green',
             9: 'ripe', 10: 'harvested', 11: 'harvested', 12: 'bare'}
    return table[m], 'temperate summer-crop calendar'


def crop_state_pixels(labels, F, season):
    """Per-pixel crop state (aux.B): imagery-observed state where informative,
    else the scene-date seasonal state."""
    state = np.zeros(labels.shape, np.uint8)
    crop = np.isin(labels, (C['crop_green'], C['crop_bare'], C['special']))
    default = CROP_STATE[season]
    state[crop] = default
    if F.get('Y') is not None:
        lush, sparse, vegp = F['lush'], F['sparse'], F['vegp']
        state[crop & lush & (vegp >= 0.5)] = CROP_STATE['green']
        ripe = crop & ~lush & (sparse | (vegp >= 0.35))
        state[ripe] = CROP_STATE['ripe'] if season in ('green', 'ripe') else CROP_STATE['harvested']
        bare = crop & (vegp < 0.2) & ~sparse
        state[bare] = CROP_STATE['harvested'] if season in ('ripe', 'harvested') else CROP_STATE['bare']
    return state


def field_ids(labels, osm_field_index=None, min_px=50):
    """Integer field ids: OSM farmland polygon index where mapped, otherwise
    connected components of crop/pasture/special pixels (roads cut fields)."""
    agri = np.isin(labels, (C['crop_green'], C['crop_bare'], C['pasture'], C['special']))
    ids = np.zeros(labels.shape, np.int32)
    nxt = 1
    if osm_field_index is not None:
        m = (osm_field_index > 0) & agri
        ids[m] = osm_field_index[m]
        nxt = int(osm_field_index.max()) + 1
    rest = agri & (ids == 0)
    lab, n = ndimage.label(rest)
    if n:
        ids[rest] = lab[rest] + nxt
    return ids


def row_direction(Y, ids, spacing_m):
    """Per-field dominant row/furrow direction from the structure tensor.

    Returns (angle_deg HxW in [0,180) measured counter-clockwise from local
    east, coherence HxW 0..1). Band-passed luminance (difference of gaussians
    ~1-4 m) keeps row/tillage texture and suppresses field-edge gradients."""
    if Y is None:
        return np.zeros(ids.shape, np.float32), np.zeros(ids.shape, np.float32)
    s1 = max(0.6, 0.6 / spacing_m)
    s2 = max(2.0, 3.0 / spacing_m)
    L = np.log(Y + 0.01)
    band = ndimage.gaussian_filter(L, s1) - ndimage.gaussian_filter(L, s2)
    gx = ndimage.sobel(band, axis=1)    # +east
    gn = -ndimage.sobel(band, axis=0)   # +north (rows run south)
    jxx, jyy, jxy = gx * gx, gn * gn, gx * gn
    angle = np.zeros(ids.shape, np.float32)
    coh = np.zeros(ids.shape, np.float32)
    n = int(ids.max())
    if n == 0:
        return angle, coh
    idx = np.arange(1, n + 1)
    sxx = ndimage.sum(jxx, ids, idx)
    syy = ndimage.sum(jyy, ids, idx)
    sxy = ndimage.sum(jxy, ids, idx)
    theta_g = 0.5 * np.arctan2(2 * sxy, sxx - syy)  # dominant gradient direction
    row_deg = (np.degrees(theta_g) + 90.0) % 180.0
    c = np.sqrt((sxx - syy) ** 2 + 4 * sxy ** 2) / np.maximum(sxx + syy, 1e-12)
    lut_a = np.zeros(n + 1, np.float32)
    lut_c = np.zeros(n + 1, np.float32)
    lut_a[1:] = row_deg
    lut_c[1:] = c
    angle = lut_a[ids]
    coh = lut_c[ids]
    return angle, coh


def field_hash(ids, seed=0):
    """Deterministic per-field random id 1..255 (0 = no field)."""
    x = (ids.astype(np.uint64) * np.uint64(2654435761) + np.uint64(seed * 97 + 12345)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(15)
    x = (x * np.uint64(2246822519)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(13)
    v = (x % np.uint64(255)).astype(np.uint8) + 1
    return np.where(ids > 0, v, 0).astype(np.uint8)


def build_aux(labels, F, osm_field_index, spacing_m, season, special_name=None, row_ok=None):
    ids = field_ids(labels, osm_field_index)
    angle, coh = row_direction(F.get('Y'), ids, spacing_m)
    aux = np.zeros(labels.shape + (4,), np.uint8)
    agri = ids > 0
    rowed = np.isin(labels, (C['crop_green'], C['crop_bare'])) | \
        ((labels == C['special']) & (special_name in ROW_SPECIALS or special_name == 'paddy'))
    aux[..., 0] = np.where(agri, np.rint(angle / 180.0 * 255) % 256, 0).astype(np.uint8)
    aux[..., 1] = field_hash(ids)
    aux[..., 2] = crop_state_pixels(labels, F, season)
    if row_ok is not None:
        # Rows only on explicit cropland (OSM farmland/crop, CDL, WorldCereal);
        # never on prairie/pasture or WorldCover-only cropland.
        rowed &= row_ok
    strength = np.clip((coh - 0.05) / 0.35, 0, 1)
    aux[..., 3] = np.where(rowed, np.rint(strength * 255), 0).astype(np.uint8)
    n_fields = int(len(np.unique(ids[agri]))) if agri.any() else 0
    return aux, {'fields': n_fields,
                 'mean_row_strength': round(float(strength[rowed].mean()), 3) if rowed.any() else 0.0}
