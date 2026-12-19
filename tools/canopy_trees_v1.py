"""MIT. Canopy-cover-driven tree infill for derived scenes (scene key canopy_trees_v1).

The prepared core trees (vegetation.instances, 8 m lattice inside ESA WorldCover tree cover) and the context trees
(surroundings.features trees, thinning lattice) leave visible gaps wherever the canopy height model (CHMv2) shows
continuous crowns: WorldCover misses scattered/edge trees, the lattice is thinned in the context ring and the crown
footprint of a scaled proxy mesh is smaller than the real crown. This tool:

1. rasterises the CHMv2 crop on a local 2 m grid out to the context radius (canopy = predicted height >= 3 m),
2. rasterises the crowns the existing core + context trees already render (approximate footprint by mesh family),
3. places additional crowns greedily on uncovered canopy: CHM local maxima first (tallest first), then a jittered
   fill pass, with biome/height allometric crown radii and per-tree random variety,
4. picks a species mesh per tree from the biome (conifer share from CGLS forest type / climate prior; palms for
   tropical coasts and OSM orchard/plantation/coconut tags; tropical umbrella broadleaf; temperate oak/birch),
5. writes hash-checked float32 instance files per (mesh, band) and the scene key read by TruthCanopyTrees.cpp.

Record (stride 8, float32): east_m, north_m, ground_up_m (NaN = runtime core terrain), yaw_deg, height_m,
crown_diameter_m, seed [0,1), shade (per-tree brightness factor ~0.75..1.05).
Bands: core (inside the core terrain rectangle), near (context ring within SHADOW_RING_M of the core edge, casts
shadows), far (beyond; no dynamic shadow casting, larger crowns, darker shade to stand in for self-shadow).
Appearance infill from modelled canopy height; positions/species are not surveyed trees.

Usage: canopy_trees_v1.py data/scenes/<scene>_classes_v3.json [...] [--budget 250000] [--dry-run]
Also re-runs tools/assign_biome_trees_v1.py on the core instances (biome species incl. coastal palms).
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
OUT_DIR = ROOT / 'data/scatter/canopy_trees_v1'
RES = 2.0                 # m per grid cell
MIN_CANOPY_M = 3.0        # CHM height counted as tree canopy (same cut as the core generator)
SHADOW_RING_M = 900.      # context trees within this distance of the core edge cast dynamic shadows
MIN_SPACING_M = dict(core=2.5, near=5.0, far=9.0)  # instance budget: minimum crown-centre spacing per band
SEED = 'canopy-trees-v1'
MIN_PATCH_M2 = 12.           # contiguous CHM canopy smaller than this is noise (smaller than one crown)
TREELESS_MIN_PATCH_M2 = 200.  # polar / tundra climates: only real stands (treeline groves) survive
TREELESS_WC_SHARE = .01       # ... and only if WorldCover maps at least this share of tree cover
STRIDE = 11  # v2 record: v1 fields + per-crown leaf colour multiplier r, g, b

M = '/Game/Vegetation/Meshes/'
B = '/Game/Vegetation/BiomeV1/'
CV1 = '/Game/Vegetation/CanopyV1/'
SOURCE = {
    'fir_a': M + 'SM_FirA', 'fir_b': M + 'SM_FirB',
    'fir_young_a': M + 'SM_FirYoungA', 'fir_young_b': M + 'SM_FirYoungB', 'fir_young_c': M + 'SM_FirYoungC',
    'open_pine': '/Game/Vegetation/Pines/SM_OpenPineB',
    'broadleaf_small': M + 'SM_BroadleafA',
    'umbrella': M + 'SM_WarmBroadleafA_Context', 'umbrella_core': M + 'SM_WarmBroadleafA',
    'trop_shrub_tall': B + 'tropical_shrub/SM_sf_tropical_shrub_2f093afb_1', 'trop_shrub_low': B + 'tropical_shrub/SM_sf_tropical_shrub_6afe1892',
    'palm_coconut_a': B + 'palm/SM_palm_coconut_a', 'palm_coconut_b': B + 'palm/SM_palm_coconut_b',
    'palm_coconut_c': B + 'palm/SM_palm_coconut_c', 'palm_sf_tropical': B + 'palm/SM_sf_palm_26e787f2',
    'oak_a': B + 'oak/SM_oak_a', 'oak_b': B + 'oak/SM_oak_b', 'oak_c': B + 'oak/SM_oak_c',
    'birch_a': B + 'birch/SM_birch_a', 'birch_b': B + 'birch/SM_birch_b', 'birch_d': B + 'birch/SM_birch_d',
    'mangrove_a': B + 'mangrove/SM_mangrove_a', 'mangrove_c': B + 'mangrove/SM_mangrove_c',
}
# veg3: opaque geometric palms (tools/run_veg_opaque_v2.py geometry, Nanite Foliage Voxelize, no alpha cards; CanopyV1
# copies with the canopy material convention by tools/author_veg_opaque_v3.py): coconut / date, tall and young.
# TT_PALMS_V1=1 keeps the masked v1 palm cards.
PALMS_V3 = os.environ.get('TT_PALMS_V1') != '1'
OV2_CAT = ROOT / 'data/assets/vegetation_opaque_v2/catalog_v2.json'
V2_PALMS = {a['variant']: a for a in json.loads(OV2_CAT.read_text())['assets'] if a['species'] == 'palm'} if PALMS_V3 and OV2_CAT.exists() else {}
for _v in V2_PALMS:
    SOURCE['palm_' + _v] = '/Game/Vegetation/OpaqueV2/palm/SM_pl2_palm_' + _v
# Nanite Foliage (voxelized) copies authored by tools/author_canopy_trees_v1.py.
MESH = {k: f"{CV1}{v.rsplit('/', 1)[1]}_CV1.{v.rsplit('/', 1)[1]}_CV1" for k, v in SOURCE.items()}
# SM_OpenPineB is already a voxelized Nanite Foliage asset (hash-checked open-pine pack; its materials cannot be copied).
MESH['open_pine'] = SOURCE['open_pine'] + '.SM_OpenPineB'
# Native (height m, crown diameter m) of each proxy, from the imported assets' bounds (Saved/trees_inspect.json).
NATIVE = {'fir_a': (18.95, 6.6), 'fir_b': (14.1, 6.1), 'fir_young_a': (8.8, 5.3), 'fir_young_b': (7.8, 4.3), 'fir_young_c': (5.9, 4.3),
          'open_pine': (14.9, 7.6), 'broadleaf_small': (4.6, 4.6), 'umbrella': (19.5, 24.4), 'umbrella_core': (19.5, 24.4), 'trop_shrub_tall': (7.0, 7.4), 'trop_shrub_low': (3.0, 4.2),
          'palm_coconut_a': (24.2, 8.8), 'palm_coconut_b': (17.4, 9.1), 'palm_coconut_c': (20.9, 9.0), 'palm_sf_tropical': (9.0, 9.0),
          'oak_a': (24.0, 22.2), 'oak_b': (16.8, 16.2), 'oak_c': (20.9, 18.3), 'birch_a': (19.2, 10.4), 'birch_b': (19.0, 9.6), 'birch_d': (15.5, 8.6),
          'mangrove_a': (6.4, 7.6), 'mangrove_c': (7.6, 7.7)}
# Broadleaf choices per biome: (min height m, max height m, [mesh keys]). First matching band wins.
BROADLEAF = {
    'tropical_rainforest': [(0, 6.5, ['trop_shrub_low', 'trop_shrub_tall', 'broadleaf_small']), (6.5, 11, ['trop_shrub_tall', 'umbrella', 'broadleaf_small']), (11, 999, ['umbrella'])],
    'tropical_savanna': [(0, 999, ['trop_shrub_tall', 'umbrella', 'broadleaf_small'])],
    'wetland': [(0, 7, ['trop_shrub_tall', 'broadleaf_small', 'trop_shrub_low']), (7, 999, ['umbrella', 'trop_shrub_tall'])],
    'temperate': [(0, 8, ['broadleaf_small', 'birch_d']), (8, 999, ['oak_a', 'oak_b', 'oak_c', 'birch_a', 'birch_b'])],
    'mediterranean': [(0, 999, ['oak_b', 'oak_c', 'broadleaf_small'])],
    'boreal': [(0, 999, ['birch_a', 'birch_b', 'birch_d'])], 'alpine': [(0, 999, ['birch_d', 'broadleaf_small'])],
    'arid_desert': [(0, 999, ['broadleaf_small', 'trop_shrub_low'])], 'arctic_tundra': [(0, 999, ['birch_d', 'broadleaf_small'])],
}
PALMS = ['palm_coconut_a', 'palm_coconut_b', 'palm_coconut_c', 'palm_sf_tropical']
for _v, _a in V2_PALMS.items():  # native size of the opaque palms from their catalog geometry
    NATIVE['palm_' + _v] = (float(_a['height_m']), float(_a['footprint_diameter_m']))
# Date palms where the climate is hot-arid / Mediterranean or OSM tags say so; coconut elsewhere (tropical coasts).
DATE_PALM_BIOMES = {'arid_desert', 'mediterranean'}
PALM_YOUNG_BELOW_M = 13.


def palm_mesh(height, key, date):
    """Palm proxy key: tall (>= 13 m) or young variants of the coconut / date palm (v1: coconut cards, short sf palm)."""
    if not V2_PALMS:
        return PALMS[int(h01(key, 'pm') * 3)] if height >= PALM_YOUNG_BELOW_M else 'palm_sf_tropical'
    kind = 'date' if date else 'coconut'
    young = height < PALM_YOUNG_BELOW_M
    pool = sorted(k for k in V2_PALMS if k.startswith(kind + '_') and ('_young_' in k) == young) or         sorted(k for k in V2_PALMS if k.startswith(kind + '_'))
    return 'palm_' + pool[int(h01(key, 'pm') * len(pool))]
TROPICAL = {'tropical_rainforest', 'tropical_savanna', 'wetland'}

# ---- v2: crown structure and colour -------------------------------------------------------------------------------
# Tall tropical broadleaf: flat umbrella crowns mixed with rounded domes (oak proxies) so a closed canopy is a field of
# distinct crowns of different shapes, not one continuous umbrella sheet.
BROADLEAF['tropical_rainforest'][-1] = (11, 999, ['umbrella', 'umbrella', 'oak_b', 'oak_c', 'oak_a'])
# Linear mean albedo of each proxy's foliage texture (alpha-masked mean of the source diffuse map; see leaf_texture_albedo()).
LEAF_TEXTURE = {
    'umbrella': 'data/assets/polyhaven/jacaranda_tree/textures/jacaranda_tree_leaves_diff_2k.png',
    'umbrella_core': 'data/assets/polyhaven/jacaranda_tree/textures/jacaranda_tree_leaves_diff_2k.png',
    'broadleaf_small': 'data/assets/polyhaven/tree_small_02/textures/tree_small_02_leaves_diff_2k.png',
    'fir_a': 'data/assets/polyhaven/fir_tree_01/textures/fir_tree_01_twig_diff_2k.png',
    'fir_b': 'data/assets/polyhaven/fir_tree_01/textures/fir_tree_01_twig_diff_2k.png',
    'fir_young_a': 'data/assets/polyhaven/fir_sapling_medium/textures/fir_sapling_medium_twigs_diff_2k.png',
    'fir_young_b': 'data/assets/polyhaven/fir_sapling_medium/textures/fir_sapling_medium_twigs_diff_2k.png',
    'fir_young_c': 'data/assets/polyhaven/fir_sapling_medium/textures/fir_sapling_medium_twigs_diff_2k.png',
    'oak_a': 'data/assets/vegetation_procedural_v1/textures/T_oak_LeafCard_BaseColor.png',
    'oak_b': 'data/assets/vegetation_procedural_v1/textures/T_oak_LeafCard_BaseColor.png',
    'oak_c': 'data/assets/vegetation_procedural_v1/textures/T_oak_LeafCard_BaseColor.png',
    'birch_a': 'data/assets/vegetation_procedural_v1/textures/T_birch_LeafCard_BaseColor.png',
    'birch_b': 'data/assets/vegetation_procedural_v1/textures/T_birch_LeafCard_BaseColor.png',
    'birch_d': 'data/assets/vegetation_procedural_v1/textures/T_birch_LeafCard_BaseColor.png',
    'mangrove_a': 'data/assets/vegetation_procedural_v1/textures/T_mangrove_LeafCard_BaseColor.png',
    'mangrove_c': 'data/assets/vegetation_procedural_v1/textures/T_mangrove_LeafCard_BaseColor.png',
    'palm_coconut_a': 'data/assets/vegetation_procedural_v1/textures/T_palm_coconut_Frond_BaseColor.png',
    'palm_coconut_b': 'data/assets/vegetation_procedural_v1/textures/T_palm_coconut_Frond_BaseColor.png',
    'palm_coconut_c': 'data/assets/vegetation_procedural_v1/textures/T_palm_coconut_Frond_BaseColor.png',
    # SM_OpenPineB keeps its own needle material (no crown-colour input); listed so its multiplier is computed against
    # the real needle colour should the material gain one.
    'open_pine': 'data/assets/polyhaven/pine_tree_01/textures/pine_tree_01_twig_diff_2k.png',
}
# Leaf (single-scattering) visible reflectance: green peak ~0.12-0.15, blue/red ~0.04-0.05 (broadleaf; needles darker).
# Luminance is the albedo the crown surface gets; the darker canopy-scale reflectance (~0.03 in Sentinel-2) has to come
# from crown geometry, shadows and in-crown occlusion, not from a darker texture.
LEAF_PRIOR_CHROMA = np.array([.22, .56, .22])
LEAF_LUM = dict(broadleaf=.095, conifer=.065, palm=.10)
# Biome crown-colour distributions used where the imagery is too coarse to resolve crowns: luminance log-sigma, chroma
# sigma, share of off-colour crowns (flowering / senescent / dead), canopy leaf-area index (in-crown light extinction).
BIOME_CROWNS = dict(
    tropical_rainforest=(.24, .030, .03, 5.5), tropical_savanna=(.20, .025, .03, 2.0), wetland=(.20, .025, .03, 3.5),
    temperate=(.18, .022, .02, 4.0), mediterranean=(.16, .020, .02, 2.5), boreal=(.15, .015, .03, 3.0),
    alpine=(.15, .015, .03, 2.5), arid_desert=(.12, .020, .01, 1.0), arctic_tundra=(.12, .015, .02, 1.0))
OFF_COLOURS = dict(flowering_red=np.array([.42, .33, .25]), flowering_yellow=np.array([.38, .45, .17]),
                   senescent=np.array([.40, .40, .20]), dead=np.array([.37, .35, .28]))
for _v in V2_PALMS:  # opaque palms: frond colour = palette texture (opaque texels of the v1 frond atlas)
    LEAF_TEXTURE['palm_' + _v] = f"data/assets/vegetation_opaque_v2/palettes/T_v2pal_palm_{_v.split('_')[0]}_Frond.png"
# Regional species (tools/regional_species_v1.py, data/assets/vegetation_regional_v1): Mediterranean cypress, stone pine,
# eucalyptus, olive as CanopyV1 proxies; where they belong comes from country (Natural Earth), Koppen class, biome and
# OSM land use / roads / water / coast at the tree (species_for shares of all trees). TT_REGIONAL_V1=0 disables.
REGIONAL = {}
if os.environ.get('TT_REGIONAL_V1') != '0':
    try:
        import regional_species_v1 as rs
        REGIONAL = {k: v for k, v in rs.proxies().items() if v.get('verified')}
    except Exception as _e:  # table missing: biome palette only
        print('regional_species_v1 unavailable:', _e)
for _k, _p in REGIONAL.items():
    MESH[_k] = _p['mesh']; NATIVE[_k] = tuple(_p['native']); LEAF_TEXTURE[_k] = _p['leaf_texture']
# Crown radius by regional crown shape (m, from height): stone pine umbrella crowns are about as wide as the tree is tall
# (the generic conifer branch caps crowns at 5 m), cypress columns ~1-2 m, olive crowns wider than tall.
SHAPE_RADIUS = {'umbrella': (.42, .5, 2.5, 10.), 'columnar': (.07, .5, .7, 2.2), 'rounded_gnarled': (.5, 1., 2., 6.)}
_LEAF_ALBEDO = {}


def foliage_texture_paths(key):
    """Foliage diffuse map(s) of a proxy: LEAF_TEXTURE, else the masked material slots of a Sketchfab proxy (import plan)."""
    import crown_gamut_v1
    return tuple(crown_gamut_v1.foliage_paths(LEAF_TEXTURE.get(key), SOURCE.get(key) or MESH.get(key)))


def leaf_texture_albedo(key):
    """Linear mean RGB of the mesh's foliage diffuse map(s) over opaque texels (alpha / alpha map > 0.5)."""
    import crown_gamut_v1
    paths = foliage_texture_paths(key)
    if paths not in _LEAF_ALBEDO:
        ft = crown_gamut_v1.foliage_texels(paths) if paths else None
        _LEAF_ALBEDO[paths] = None if ft is None else ft[0]
    rgb = _LEAF_ALBEDO[paths]
    return None if rgb is None else np.asarray(rgb, float)  # None: no readable source texture


def srgb_to_linear(c):
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


class CanopyImagery:
    """Scene imagery (finest first: core, collar, surroundings) as approximately linear reflectance.

    Sentinel-2 L2A TCI is linearly scaled reflectance (0..~0.25 -> 0..255); other products (NAIP etc.) are display
    encoded and are sRGB-decoded. A per-image dark-object offset (0.5th percentile per channel) removes path radiance
    / haze so crown chromaticity is comparable between products."""

    def __init__(self, scene, max_px=6000):
        t = scene['terrain']; sc = scene.get('surroundings') or {}; src = sc.get('source') or {}
        cand = [(t.get('imagery_file'), t.get('imagery_extent_m'), (t.get('imagery_source') or {}).get('provider', '')),
                (sc.get('collar_imagery_file'), sc.get('collar_imagery_extent_m'), (src.get('collar_imagery') or {}).get('provider', '')),
                (sc.get('imagery_file'), sc.get('imagery_extent_m'), (src.get('imagery') or {}).get('provider', ''))]
        self.sources = []
        for path, ext, provider in cand:
            if not path or not ext or not (ROOT / path).exists():
                continue
            im = Image.open(ROOT / path).convert('RGB')
            gsd0 = (ext['east_m'] - ext['west_m']) / im.width
            f = max(1, int(math.ceil(im.width / max_px)), int(1. / max(gsd0, 1e-3)))  # >= ~1 m texels are enough for crowns
            if f > 1:
                im = im.resize((im.width // f, im.height // f), Image.BOX)
            a = np.asarray(im, np.float32) / 255
            linear = 'Sentinel-2' in provider and 'TCI' in provider
            boa = 'BOA reflectance' in provider  # sentinel_season_v2 product='boa': sRGB + soft shoulder, exact inverse
            if boa:
                from sentinel_season_v2 import boa_reflectance
                a = boa_reflectance(a * 255)
            else:
                a = a * .25 if linear else srgb_to_linear(a)
            if not boa:  # BOA is already atmospherically corrected: a dark-object offset would only bias the chroma
                a = np.clip(a - np.percentile(a.reshape(-1, 3)[::7], .5, axis=0), 0, None)
            a = a.astype(np.float32)
            integ = np.zeros((a.shape[0] + 1, a.shape[1] + 1, 3), np.float64); integ[1:, 1:] = a.cumsum(0).cumsum(1)
            self.sources.append(dict(path=path, ext=ext, img=a, integ=integ, gsd=(ext['east_m'] - ext['west_m']) / a.shape[1],
                                     encoding='boa_srgb_shoulder_v1' if boa else 'linear_tci' if linear else 'srgb', provider=provider))

    def sample(self, east, north, radius):
        """Mean RGB over the crown (box of side 1.4 r) or bilinear where the GSD is coarser; returns rgb, gsd, source index."""
        east = np.asarray(east, float); north = np.asarray(north, float); radius = np.asarray(radius, float)
        rgb = np.full((len(east), 3), np.nan); gsd = np.full(len(east), np.inf); idx = np.full(len(east), -1)
        for k, s in enumerate(self.sources):
            e = s['ext']; H, W = s['img'].shape[:2]
            x = (east - e['west_m']) / (e['east_m'] - e['west_m']) * W; y = (e['north_m'] - north) / (e['north_m'] - e['south_m']) * H
            todo = (idx < 0) & (x >= 1) & (x < W - 1) & (y >= 1) & (y < H - 1)
            if not todo.any():
                continue
            hw = np.maximum(.7 * radius[todo] / s['gsd'], .5)
            x0 = np.clip(np.round(x[todo] - hw), 0, W - 1).astype(int); x1 = np.clip(np.round(x[todo] + hw), x0 + 1, W).astype(int)
            y0 = np.clip(np.round(y[todo] - hw), 0, H - 1).astype(int); y1 = np.clip(np.round(y[todo] + hw), y0 + 1, H).astype(int)
            I = s['integ']; area = ((x1 - x0) * (y1 - y0))[:, None]
            box = (I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]) / area
            rgb[todo] = box; gsd[todo] = s['gsd']; idx[todo] = k
        return rgb, gsd, idx


def lum3(c):
    return np.asarray(c) @ np.array([.2126, .7152, .0722])


def crown_colours(trees, imagery, biome):
    """Per-crown linear leaf albedo (instance multiplier = albedo / proxy texture albedo).

    Relative crown-to-crown variation is measured from the imagery where it resolves the crown (weight w from crown
    diameter / GSD); the unresolved part is drawn from the biome distribution. Mean chromaticity: imagery canopy median
    blended with the leaf-reflectance prior; luminance: the leaf albedo prior by crown kind. A biome share of off-colour
    crowns (flowering, senescent, dead) is added by hash."""
    if not trees:
        return dict()
    sl, sc, special, lai = BIOME_CROWNS.get(biome, BIOME_CROWNS['temperate'])
    e = np.array([t['e'] for t in trees]); n = np.array([t['n'] for t in trees]); r = np.array([.5 * t['d'] for t in trees])
    rgb, gsd, idx = imagery.sample(e, n, r) if imagery.sources else (np.full((len(trees), 3), np.nan), np.full(len(trees), np.inf), np.full(len(trees), -1))
    ok = np.isfinite(rgb).all(1) & (lum3(np.nan_to_num(rgb)) > 1e-4)
    chroma = rgb / np.maximum(rgb.sum(1, keepdims=True), 1e-6)
    refs = {}
    for k in set(idx[ok].tolist()):
        m = ok & (idx == k)
        refs[k] = (np.median(lum3(rgb[m])), np.median(chroma[m], 0))
    finest = min(refs, default=None)
    target = LEAF_PRIOR_CHROMA.copy()
    if finest is not None:
        target = .6 * refs[finest][1] + .4 * LEAF_PRIOR_CHROMA
    target /= target.sum()
    lr = np.ones(len(trees)); dc = np.zeros((len(trees), 3)); w = np.zeros(len(trees))
    for k, (L0, c0) in refs.items():
        m = ok & (idx == k)
        lr[m] = np.clip(lum3(rgb[m]) / max(L0, 1e-6), .35, 2.8); dc[m] = np.clip(chroma[m] - c0, -.08, .08)
        w[m] = np.clip((2 * r[m] / gsd[m] - 1) / 3, 0, 1)
    g1 = np.array([h01(t['e'], t['n'], 'cl') for t in trees]); g2 = np.array([h01(t['e'], t['n'], 'cr') for t in trees])
    g3 = np.array([h01(t['e'], t['n'], 'cb') for t in trees])
    from scipy.special import ndtri
    z1, z2, z3 = (ndtri(np.clip(g, 1e-4, 1 - 1e-4)) for g in (g1, g2, g3))
    q = np.sqrt(1 - w ** 2)
    lfac = np.exp(w * np.log(lr) + q * sl * z1)
    dch = w[:, None] * dc
    dch[:, 0] += q * sc * z2; dch[:, 2] += q * sc * z3; dch[:, 1] -= q * sc * (z2 + z3)
    out = {}; counts = dict(imagery_resolved=0, off_colour=0)
    known_lum = float(np.median([lum3(leaf_texture_albedo(k)) for k in LEAF_TEXTURE if leaf_texture_albedo(k) is not None]))
    keys = list(OFF_COLOURS)
    off = np.zeros(len(trees), bool)
    for i, t in enumerate(trees):
        ch = np.clip(target + dch[i], .05, .9); ch /= ch.sum()
        sh = h01(t['e'], t['n'], 'special'); off[i] = False
        if sh < special and t['kind'] != 'palm':
            off[i] = True
            pool = (keys + ['senescent', 'dead']) if biome in TROPICAL else ['senescent', 'dead']
            ch = OFF_COLOURS[pool[int(h01(t['e'], t['n'], 'sk') * len(pool))]]; counts['off_colour'] += 1
        kind = t['kind'] if t['kind'] in LEAF_LUM else 'broadleaf'
        albedo = ch * (LEAF_LUM[kind] * float(np.clip(lfac[i], .45, 2.)) / max(lum3(ch), 1e-6))
        tex = leaf_texture_albedo(t['mesh'])
        if tex is None:  # unknown texture: luminance level only, chroma as the crown's deviation from the scene target
            mult = ch / target * lum3(albedo) / known_lum
        else:
            mult = albedo / np.maximum(tex, 1e-3)
        # Bounded chroma correction: a texture whose blue (say) is near zero would otherwise get a large gain that also
        # amplifies its non-leaf texels; keep each channel within a factor 1.8 of the multiplier's geometric mean.
        lm = np.log(np.maximum(mult, 1e-4)); c = lm.mean(); mult = np.exp(c + np.clip(lm - c, -math.log(1.8), math.log(1.8)))
        t['rgb'] = np.clip(mult, .03, 6.)
        counts['imagery_resolved'] += int(w[i] >= .5)
    # Leaf-albedo gamut (tools/crown_gamut_v1.py): the rendered mean (texture x multiplier) stays a plausible leaf /
    # off-colour crown colour for the biome, and the chroma correction may not push the texture's texels into blue /
    # purple (a low-blue texture with a large blue gain lifts its grey and highlight texels: the blue crowns).
    import crown_gamut_v1
    by_mesh = {}
    for i, t in enumerate(trees):
        by_mesh.setdefault(t['mesh'], []).append(i)
    gamut = dict(projected=0, shrunk=0)
    for mesh, idx in by_mesh.items():
        m, st = crown_gamut_v1.constrain(np.array([trees[i]['rgb'] for i in idx]), foliage_texture_paths(mesh), biome, off[idx])
        for k in gamut:
            gamut[k] += st[k]
        for i, v in zip(idx, np.clip(m, .03, 6.)):
            trees[i]['rgb'] = [round(float(x), 4) for x in v]
    counts['gamut'] = dict(gamut, tool='tools/crown_gamut_v1.py', unreadable_textures=sorted(k for k in by_mesh if not foliage_texture_paths(k)))
    return dict(target_chroma=[round(float(v), 4) for v in target], imagery_sources=[dict(path=s['path'], gsd_m=round(s['gsd'], 3),
                encoding=s['encoding']) for s in imagery.sources], crowns_sampled=int(ok.sum()), **counts,
                biome_distribution=dict(lum_log_sigma=sl, chroma_sigma=sc, off_colour_share=special, leaf_area_index=lai))


def segment_crowns(chm, canopy_free, res=RES):
    """CHM crown segmentation: variable-window local maxima (window grows with height) as tree tops, marker watershed
    on the inverted smoothed CHM, crown = segment pixels at >= 2/3 of the top height (lower pixels are gaps / lower
    strata). Returns arrays (i, j, top height, crown radius m) sorted tallest first."""
    h = np.nan_to_num(chm, nan=0).astype(np.float32)
    sm = ndimage.gaussian_filter(h, .8)
    tops = np.zeros(h.shape, bool)
    # window radius ~ 0.1 h + 1 m (crown radius grows with height); sizes in cells
    for lo, hi, size in ((MIN_CANOPY_M, 12, 3), (12, 24, 5), (24, 40, 7), (40, 999, 9)):
        band = (sm >= lo) & (sm < hi)
        tops |= band & (sm >= ndimage.maximum_filter(sm, size=size) - 1e-4)
    tops &= canopy_free
    markers, count = ndimage.label(tops)
    if count == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0)
    inv = np.clip(65000 - sm * 1000, 0, 65000).astype(np.uint16)
    markers = markers.astype(np.int32); markers[~canopy_free] = -1  # background floods into low gaps
    seg = ndimage.watershed_ift(inv, markers)
    seg[~canopy_free] = 0
    lab = np.arange(1, count + 1)
    top = ndimage.maximum(h, seg, lab)
    pos = ndimage.maximum_position(sm * (markers > 0), markers, lab)
    toph = np.asarray(top, float)
    # crown pixels: height >= 2/3 of the segment's top
    thr = np.zeros(count + 1, np.float32); thr[1:] = toph * (2. / 3.)
    crown = (seg > 0) & (h >= thr[np.clip(seg, 0, None)])
    area = ndimage.sum(crown, seg, lab) * res * res
    rad = np.sqrt(np.asarray(area, float) / math.pi)
    ii = np.array([p[0] for p in pos], int); jj = np.array([p[1] for p in pos], int)
    order = np.argsort(-toph)
    return ii[order], jj[order], toph[order], rad[order]


def h01(*parts):
    return int.from_bytes(hashlib.sha256(':'.join(map(str, (SEED,) + parts)).encode()).digest()[:8], 'big') / 2 ** 64


def crown_radius(kind, height, biome, shape=None):
    if shape in SHAPE_RADIUS:
        a, b, lo, hi = SHAPE_RADIUS[shape]
        return float(np.clip(a * height + b, lo, hi))
    if kind == 'palm':
        return float(np.clip(.18 * height + 2.2, 3., 5.5))
    if kind == 'conifer':
        return float(np.clip(.16 * height + 1.0, 1.5, 5.0))
    if biome in TROPICAL:
        return float(np.clip(.32 * height + 1.5, 2.2, 10.))
    return float(np.clip(.26 * height + 1.2, 2., 8.5))


def palm_height(chm_height, key):
    """CHMv2 underestimates the thin, open crowns of coconut stands (plantation palms read 3-5 m); use a palm height
    prior of 8-18 m unless the model is taller."""
    return max(float(chm_height), 8. + 10. * h01(key, 'ph'))


def conifer_mesh(height, key, open_ok):
    if height < 10.5:
        return ('fir_young_a', 'fir_young_b', 'fir_young_c')[int(h01(key, 'cy') * 3)]
    if open_ok and h01(key, 'op') < .35 and height <= 24:
        return 'open_pine'
    return 'fir_b' if height < 16.5 else ('fir_a', 'fir_b')[int(h01(key, 'cf') * 2)]


def broadleaf_mesh(height, key, biome):
    for lo, hi, keys in BROADLEAF.get(biome, BROADLEAF['temperate']):
        if lo <= height < hi:
            return keys[int(h01(key, 'bl') * len(keys))]
    return 'broadleaf_small'


def existing_footprint_radius(tree):
    """Approximate rendered crown radius of an existing core/context tree (FTruthTreePalette families)."""
    h = float(tree.get('height_m') or 0); w = float(tree.get('width_scale') or 1)
    mesh = tree.get('mesh_v1') or ''
    if mesh:
        for key, path in MESH.items():
            if path == mesh or (key in SOURCE and mesh.startswith(SOURCE[key] + '.')):
                nh, nd = NATIVE[key]; return .5 * nd / nh * h * w
        return .45 * h * w  # BiomeV1 species: crown diameter ~0.5-1x height
    if tree.get('visual_form') == 'warm_needleleaf_wetland':
        return .5 * .56 * h * w
    if tree.get('kind') == 'conifer':
        return .5 * (.36 if h >= 11.5 else .62) * h * w
    if tree.get('ecology_profile') == 'low_latitude_temperate':
        return .5 * 1.25 * h * w
    return .5 * .99 * h * w


class Grid:
    def __init__(self, scene, radius):
        self.lat0, self.lon0 = scene['origin']['latitude'], scene['origin']['longitude']
        a, e2 = 6378137.0, 6.69437999014e-3; phi = math.radians(self.lat0)
        self.n = a / math.sqrt(1 - e2 * math.sin(phi) ** 2); self.m = a * (1 - e2) / (1 - e2 * math.sin(phi) ** 2) ** 1.5
        self.cos = math.cos(phi)
        self.size = int(math.ceil(2 * radius / RES)); self.r = self.size * RES / 2
        c = (np.arange(self.size) + .5) * RES - self.r
        self.east = c; self.north = -c  # row 0 = north
    def lonlat(self, east, north):
        return self.lon0 + np.degrees(np.asarray(east) / (self.n * self.cos)), self.lat0 + np.degrees(np.asarray(north) / self.m)
    def ij(self, east, north):
        return ((self.r - np.asarray(north)) / RES).astype(int), ((np.asarray(east) + self.r) / RES).astype(int)
    def px(self, east, north):
        return (np.asarray(east) + self.r) / RES, (self.r - np.asarray(north)) / RES


def chm_grid(scene, grid):
    """Nearest CHMv2 height per grid cell (NaN = not covered/invalid)."""
    from ecology import CanopySampler
    sampler = CanopySampler(scene['canopy_evidence'])
    to_merc = Transformer.from_crs(4326, 3857, always_xy=True)
    out = np.full((grid.size, grid.size), np.nan, np.float32)
    for row0 in range(0, grid.size, 256):
        rows = np.arange(row0, min(grid.size, row0 + 256))
        E, N = np.meshgrid(grid.east, grid.north[rows])
        lon, lat = grid.lonlat(E, N); x, y = to_merc.transform(lon, lat)
        block = out[rows]
        for (a, b, c, d, e, f), height, valid in sampler.tiles:
            col = np.floor((x - c) / a).astype(int); row = np.floor((y - f) / e).astype(int)
            ok = (row >= 0) & (row < height.shape[0]) & (col >= 0) & (col < height.shape[1]) & np.isnan(block)
            rr, cc = row[ok], col[ok]; good = valid[rr, cc]
            vals = np.where(good, height[rr, cc], np.nan).astype(np.float32)
            block[ok] = vals
        out[rows] = block
    return out


def chm_points(scene, east, north):
    """Nearest CHMv2 height at local east/north points (NaN = not covered/invalid)."""
    from ecology import CanopySampler
    g = Grid(scene, 1.)
    sampler = CanopySampler(scene['canopy_evidence'])
    lon, lat = g.lonlat(np.asarray(east, float), np.asarray(north, float))
    x, y = Transformer.from_crs(4326, 3857, always_xy=True).transform(lon, lat)
    out = np.full(np.shape(x), np.nan, np.float32)
    for (a, b, c, d, e, f), height, valid in sampler.tiles:
        col = np.floor((x - c) / a).astype(int); row = np.floor((y - f) / e).astype(int)
        ok = (row >= 0) & (row < height.shape[0]) & (col >= 0) & (col < height.shape[1]) & np.isnan(out)
        rr, cc = row[ok], col[ok]
        out[ok] = np.where(valid[rr, cc], height[rr, cc], np.nan)
    return out


def coast_lines(scene):
    """Coastline polylines (local m) from the surroundings OSM coastline file, else coast water polygons."""
    from prepare_scene import local_point
    lat0, lon0 = scene['origin']['latitude'], scene['origin']['longitude']; lines = []
    path = (scene.get('surroundings') or {}).get('coastline_file')
    if path and (ROOT / path).exists():
        data = json.loads((ROOT / path).read_text(encoding='utf-8'))
        for el in data.get('elements', []):
            g = el.get('geometry')
            if el.get('type') == 'way' and g and len(g) > 1:
                lines.append([local_point(p['lat'], p['lon'], lat0, lon0, None)[:2] for p in g])
    for poly in (scene.get('coast') or {}).get('water_polygons', []):
        lines.append([p[:2] for p in poly])
    return lines


def distance_to_coast(grid, lines):
    if not lines:
        return np.full((grid.size, grid.size), np.inf, np.float32)
    img = Image.new('1', (grid.size, grid.size), 0); d = ImageDraw.Draw(img)
    for line in lines:
        pts = [tuple(p) for p in zip(*grid.px(np.array(line)[:, 0], np.array(line)[:, 1]))]
        d.line(pts, fill=1, width=2)
    mask = np.array(img, bool)
    if not mask.any():
        return np.full((grid.size, grid.size), np.inf, np.float32)
    return (ndimage.distance_transform_edt(~mask) * RES).astype(np.float32)


def palm_polygons(scene, date_only=False):
    """OSM areas whose tags say palms/plantation (core landcover list); date_only: tags that name date palms."""
    out = []
    for lc in scene.get('landcover') or []:
        t = lc.get('tags') or {}
        txt = ' '.join(str(v).lower() for v in t.values())
        if date_only:
            if 'date' in txt and 'palm' in txt or t.get('trees') == 'date_palms':
                fp = lc.get('footprint')
                if fp and len(fp) > 2:
                    out.append([p[:2] for p in fp])
            continue
        if t.get('landuse') in ('orchard', 'plantation') and ('palm' in txt or 'coconut' in txt or t.get('landuse') == 'plantation') \
                or 'coconut' in txt or t.get('trees') in ('coconut_palms', 'palm_trees', 'oil_palms', 'date_palms'):
            fp = lc.get('footprint')
            if fp and len(fp) > 2:
                out.append([p[:2] for p in fp])
    return out


def rasterize_polys(grid, polys, buffer_px=0):
    img = Image.new('1', (grid.size, grid.size), 0); d = ImageDraw.Draw(img)
    for poly in polys:
        p = np.asarray(poly, float)
        if len(p) < 3:
            continue
        d.polygon([tuple(q) for q in zip(*grid.px(p[:, 0], p[:, 1]))], fill=1)
    mask = np.array(img, bool)
    return ndimage.binary_dilation(mask, iterations=buffer_px) if buffer_px else mask


def stamp(cov, grid, east, north, radius):
    i, j = grid.ij(east, north); rp = int(math.ceil(radius / RES))
    i0, i1, j0, j1 = max(0, i - rp), min(grid.size, i + rp + 1), max(0, j - rp), min(grid.size, j + rp + 1)
    if i0 >= i1 or j0 >= j1:
        return
    yy, xx = np.ogrid[i0:i1, j0:j1]
    cov[i0:i1, j0:j1] |= ((yy - i) ** 2 + (xx - j) ** 2) <= (radius / RES) ** 2


def restore_lattice(scene):
    """Idempotent re-runs: put back the core lattice trees a previous v2 run replaced (stashed with their list index)."""
    stash = (scene.get('canopy_trees_v1') or {}).get('core_lattice_stash')
    if not stash or not (ROOT / stash['file']).exists():
        return 0
    blob = (ROOT / stash['file']).read_bytes()
    if hashlib.sha256(blob).hexdigest() != stash['sha256']:
        raise ValueError('lattice stash hash mismatch: ' + stash['file'])
    instances = scene['vegetation']['instances']; ids = {t['id'] for t in instances}
    # never restore a trunk into a core building added since the stash was written (relation buildings v5)
    import shapely
    walls = [shapely.Polygon([p[:2] for p in b['footprint']]).buffer(0).buffer(-0.3) for b in scene.get('buildings') or []]
    walls = shapely.union_all([w for w in walls if not w.is_empty]) if walls else None
    if walls is not None:
        shapely.prepare(walls)
    for k, t in sorted(json.loads(blob), key=lambda r: r[0]):
        if t['id'] not in ids and not (walls is not None and shapely.contains_xy(walls, t['position'][0], t['position'][1])):
            instances.insert(min(k, len(instances)), t)
    return stash['count']


class RegionalPicker:
    """Per-tree regional species draw: country once per scene, Koppen per tree, land-use hints from rasters."""

    def __init__(self, scene, grid, biome, road_mask, water_mask, coast):
        self.on = bool(REGIONAL); self.counts = {}; self.country = None
        if not self.on:
            return
        self.biome = biome
        try:
            import country_lookup_v1
            self.country = country_lookup_v1.country_code(grid.lat0, grid.lon0)
        except Exception:
            self.country = None
        self.hints = []  # (hint, mask)
        polys = {}
        for lc in scene.get('landcover') or []:
            fp = lc.get('footprint')
            if fp and len(fp) > 2:
                for h in rs.land_use_hints(lc.get('tags') or {}):
                    polys.setdefault(h, []).append([q[:2] for q in fp])
        for h, ps in polys.items():
            self.hints.append((h, rasterize_polys(grid, ps)))
        if road_mask is not None:
            self.hints.append(('roadside', ndimage.binary_dilation(road_mask, iterations=4)))       # ~8 m from the carriageway
        if water_mask is not None and water_mask.any():
            self.hints.append(('riparian', ndimage.binary_dilation(water_mask, iterations=15)))    # ~30 m from inland water
        if coast is not None:
            self.hints.append(('coastal_dune', coast < 300.))
        self.cache = {}

    def pick(self, i, j, key, height, koppen):
        if not self.on:
            return None
        hints = tuple(sorted(h for h, m in self.hints if m[i, j]))
        ck = (koppen, hints)
        if ck not in self.cache:
            self.cache[ck] = rs.species_for(0., 0., self.biome, koppen, list(hints) or None, country=self.country or 'XX')
        u = h01(key, 'regional'); acc = 0.
        for k, wgt in self.cache[ck]:
            acc += wgt
            if u < acc:
                sp = REGIONAL[k]['species'] if k in REGIONAL else None
                cands = [kk for kk, p in REGIONAL.items() if p['species'] == sp]
                if not cands or height > 1.6 * max(REGIONAL[c]['native'][0] for c in cands):
                    return None  # implausibly tall for this species (or proxy missing): biome palette
                best = min(cands, key=lambda c: abs(math.log(max(height, 1.) / REGIONAL[c]['native'][0])) + .15 * h01(key, c))
                self.counts[sp] = self.counts.get(sp, 0) + 1
                return best
        return None


def prepare(scene_path, budget=250000, dry=False):
    import assign_biome_trees_v1
    from ecology import ClimateSampler, ForestTypeSampler, forest_conifer_fraction, profile
    from context_features import SurfaceSampler
    import scene_io_v1
    scene_path = Path(scene_path); scene = json.loads(scene_path.read_text(encoding='utf-8'))
    read_state = scene_io_v1.key_hashes(scene)  # other tools edit the same scene meanwhile: write back only our keys
    biome = scene['ground_materials']['surface_classes_v3'].get('biome', 'temperate')
    restored = restore_lattice(scene)
    assigned = assign_biome_trees_v1.assign(scene, biome)
    remapped = 0
    features = scene['surroundings']['features']; fpath = ROOT / features['file']
    ctx = json.loads(fpath.read_text(encoding='utf-8'))
    radius = float(features.get('radius_m') or 3000)
    grid = Grid(scene, radius)
    chm = chm_grid(scene, grid)
    canopy = np.nan_to_num(chm, nan=0) >= MIN_CANOPY_M
    yy, xx = np.meshgrid(grid.north, grid.east, indexing='ij')
    inside = np.hypot(xx, yy) <= radius
    canopy &= inside
    w, s, e, n = scene['surroundings']['core_bounds_m']
    core = (xx >= w) & (xx <= e) & (yy >= s) & (yy <= n)
    # Exclusions: core buildings (+1.5 m), core roads (half width + 1 m), context buildings, water polygons.
    blocks = [b['footprint'] for b in scene.get('buildings', [])]
    blocks += [[p[:2] for p in ring[0]] for b in ctx.get('buildings', []) for ring in [b.get('wall_rings') or [[]]] if len(ring[0]) > 2]
    excl = rasterize_polys(grid, blocks, 1)
    img = Image.new('1', (grid.size, grid.size), 0); d = ImageDraw.Draw(img)
    for r in scene.get('roads', []):
        p = np.asarray(r['points'], float)
        if len(p) > 1:
            d.line([tuple(q) for q in zip(*grid.px(p[:, 0], p[:, 1]))], fill=1, width=max(1, int(round((float(r.get('width_m', 6)) + 2) / RES))))
    excl |= np.array(img, bool)
    # Exact trunk clearance from the carriageway: the 2 m raster line above leaves trunks standing in the asphalt edge
    # (PIL line joins / diagonal widths + the +-1 m candidate jitter; tools/scene_qa_v1.py tree_on_road). A trunk must
    # stand >= 1 m outside the mapped road width (half width + 1 m around the centreline).
    import shapely
    road_clear = None
    lines = [shapely.LineString([q[:2] for q in r['points']]).buffer(float(r.get('width_m', 6)) / 2 + 1.0)
             for r in scene.get('roads', []) if len(r.get('points') or []) > 1]
    if lines:
        road_zone = shapely.union_all(lines); shapely.prepare(road_zone)
        road_clear = lambda ee, nn: not shapely.contains_xy(road_zone, ee, nn)  # noqa: E731
    excl |= rasterize_polys(grid, (scene.get('coast') or {}).get('water_polygons', []))
    excl |= rasterize_polys(grid, [rg['exterior'] for bd in (scene.get('inland_water') or {}).get('bodies', []) for rg in bd.get('regions', [])])
    lcr = scene.get('landcover_raster')
    if lcr:  # WorldCover built-up (50) and permanent water (80) inside the core raster extent
        cls = np.array(Image.open(ROOT / lcr['file']))
        u = ((xx - lcr['west_m']) / (lcr['east_m'] - lcr['west_m']) * cls.shape[1]).astype(int)
        v = ((lcr['north_m'] - yy) / (lcr['north_m'] - lcr['south_m']) * cls.shape[0]).astype(int)
        ok = (u >= 0) & (u < cls.shape[1]) & (v >= 0) & (v < cls.shape[0])
        c = np.zeros_like(u); c[ok] = cls[v[ok], u[ok]]
        excl |= ok & np.isin(c, (50, 80))
    canopy_free = canopy & ~excl
    # Treeless-biome guard: CHM noise, rock, snow edges or structures can read >= 3 m. Where the Koppen class (polar ET/EF)
    # or the biome says no trees AND WorldCover shows (almost) no tree cover, no crowns are placed at all; elsewhere
    # isolated specks smaller than a crown are dropped, with a larger minimum patch in treeless climates near treeline.
    from ecology import ClimateSampler as _CS, profile as _profile
    wc_tree_share = None
    if lcr:
        valid = cls > 0
        wc_tree_share = float((cls[valid] == 10).mean()) if valid.any() else None
    origin_trees = True
    if scene.get('ecology'):
        try:
            origin_trees = _profile(_CS(scene['ecology']).at(grid.lon0, grid.lat0)[0], grid.lat0).get('trees', True)
        except ValueError:
            pass
    treeless = biome == 'arctic_tundra' or not origin_trees
    guard = dict(treeless_climate=treeless, worldcover_tree_share=None if wc_tree_share is None else round(wc_tree_share, 4))
    if treeless and (wc_tree_share is None or wc_tree_share < TREELESS_WC_SHARE):
        guard['dropped_canopy_cells'] = int(canopy_free.sum()); canopy_free[:] = False; guard['rule'] = 'no_crowns'
    else:
        min_cells = int(math.ceil((TREELESS_MIN_PATCH_M2 if treeless else MIN_PATCH_M2) / RES ** 2))
        lab, nlab = ndimage.label(canopy_free)
        if nlab:
            size = np.bincount(lab.ravel()); small = size < min_cells; small[0] = False
            drop = small[lab]; guard['dropped_canopy_cells'] = int(drop.sum()); canopy_free &= ~drop
        guard['rule'] = f'min_patch_{min_cells * RES ** 2:.0f}m2'
    # Existing crowns.
    covered = np.zeros_like(canopy)
    # The context ring is fully regenerated here (TruthContextFeatures skips its lattice trees when replace_context_trees),
    # so only the core lattice trees count as existing crowns.
    existing = list((scene.get('vegetation') or {}).get('instances') or [])
    for t in existing:
        stamp(covered, grid, t['position'][0], t['position'][1], .85 * existing_footprint_radius(t))
    old = covered.copy()
    for t in ctx.get('trees') or []:
        stamp(old, grid, t['position'][0], t['position'][1], .85 * existing_footprint_radius(t))
    before = float((old & canopy).sum() / max(1, canopy.sum()))
    before_core = float((old & canopy & core).sum() / max(1, (canopy & core).sum()))
    # Samplers for kind/species.
    climate = ClimateSampler(scene['ecology']) if scene.get('ecology') else None
    forest = ForestTypeSampler(scene['forest_type']) if scene.get('forest_type') else None
    coast = distance_to_coast(grid, coast_lines(scene)) if biome in TROPICAL or REGIONAL else None
    # Explicit OSM palm tags (e.g. date-palm orchards in desert oases) hold in any biome; coastal palms stay tropical-only.
    palm_polys = palm_polygons(scene)
    palm_mask = rasterize_polys(grid, palm_polys) if palm_polys else None
    date_polys = palm_polygons(scene, date_only=True)
    date_mask = rasterize_polys(grid, date_polys) if date_polys else None
    is_date = lambda i, j: biome in DATE_PALM_BIOMES or (date_mask is not None and bool(date_mask[i, j]))
    road_img = Image.new('1', (grid.size, grid.size), 0); rd = ImageDraw.Draw(road_img)
    for rr in scene.get('roads', []):
        rp = np.asarray(rr['points'], float)
        if len(rp) > 1:
            rd.line([tuple(q) for q in zip(*grid.px(rp[:, 0], rp[:, 1]))], fill=1, width=max(1, int(round(float(rr.get('width_m', 6)) / RES))))
    water = rasterize_polys(grid, [rg['exterior'] for bd in (scene.get('inland_water') or {}).get('bodies', []) for rg in bd.get('regions', [])])
    regional = RegionalPicker(scene, grid, biome, np.array(road_img, bool), water, coast)

    def koppen_at(ee, nn):
        if not climate:
            return None
        lon, lat = grid.lonlat(ee, nn)
        try:
            return climate.at(float(lon), float(lat))[0]
        except ValueError:
            return None
    sea_level = -float(scene['origin'].get('altitude_m') or 0)
    # Core lattice trees -> CanopyV1 (Nanite Foliage) proxies with allometric crown widths: tropical palms near coasts /
    # plantations, umbrella crowns for tall tropical broadleaf, biome broadleaf, fir palette for conifers (the core
    # proxies otherwise stretch a 4.6 m sapling to canopy height). Special forms (wetland cypress, open pine) are kept.
    lattice_m = float((scene.get('vegetation') or {}).get('candidate_spacing_m') or 8.)
    for t in (scene.get('vegetation') or {}).get('instances') or []:
        if t.get('visual_form'):
            continue
        ee, nn = t['position'][:2]; i, j = grid.ij(ee, nn); h = float(t['height_m']); tid = t['id']
        if not (0 <= i < grid.size and 0 <= j < grid.size):
            continue
        if t.get('kind') == 'conifer':
            key = conifer_mesh(h, tid, False); kind = 'conifer'
        else:
            kind = 'broadleaf'
            pp = 0.
            if biome in TROPICAL or (palm_mask is not None and palm_mask[i, j]):
                pp = .9 if palm_mask is not None and palm_mask[i, j] else (0. if coast is None else (.75 if coast[i, j] < 250 else max(0., .75 * (1 - (float(coast[i, j]) - 250) / 650))))
            if pp and h01(tid, 'palm') < pp:
                h = palm_height(h, tid); kind = 'palm'; key = palm_mesh(h, tid, is_date(i, j)); t['height_m'] = h
            else:
                key = broadleaf_mesh(h, tid, biome)
                if key == 'umbrella':
                    key = 'umbrella_core'
        shape = None
        if kind != 'palm' and not (palm_mask is not None and palm_mask[i, j]):
            reg = regional.pick(i, j, tid, h, koppen_at(ee, nn))
            if reg:
                key = reg; kind = REGIONAL[reg]['kind']; shape = REGIONAL[reg]['crown_shape']
        nh, nd = NATIVE[key]
        target = 2 * crown_radius(kind, h, biome, shape) * (.8 + .4 * h01(tid, 'r'))
        # Lattice trees stand on a candidate grid: crowns much wider than its spacing merge into a flat, shadowless sheet.
        # Keep them about one to 1.6 cells wide so individual crowns and the shaded gaps between them stay visible.
        target = min(target, lattice_m * (1.0 + .6 * h01(tid, 'cap')))
        t['mesh_v1'] = MESH[key]; t['width_scale'] = round(float(np.clip(target / (nd / nh * h), .45, 2.)), 3); remapped += 1
    # v2: core lattice trees standing on CHM canopy are replaced by crowns segmented from the CHM (positions, heights and
    # crown sizes from the canopy structure instead of an 8 m lattice); special forms and trees off the CHM stay.
    instances = (scene.get('vegetation') or {}).get('instances') or []
    replaced = []
    for k, t in enumerate(instances):
        i, j = grid.ij(t['position'][0], t['position'][1])
        if t.get('visual_form') or not str(t.get('mesh_v1', '')).startswith(CV1) or not (0 <= i < grid.size and 0 <= j < grid.size):
            continue
        if np.isfinite(chm[i, j]) and chm[i, j] >= MIN_CANOPY_M and not excl[i, j]:
            replaced.append(k)
    stash = None
    if replaced:
        rows = [[k, instances[k]] for k in replaced]
        blob = json.dumps(rows, separators=(',', ':')).encode(); sha = hashlib.sha256(blob).hexdigest()
        f = OUT_DIR / f'lattice_{sha[:20]}.json'
        if not dry:
            OUT_DIR.mkdir(parents=True, exist_ok=True); f.write_bytes(blob)
        stash = dict(file=f.relative_to(ROOT).as_posix(), sha256=sha, count=len(rows))
        drop = set(replaced); scene['vegetation']['instances'] = instances = [t for k, t in enumerate(instances) if k not in drop]
    covered[:] = False
    for t in instances:
        stamp(covered, grid, t['position'][0], t['position'][1], .85 * existing_footprint_radius(t))
    # Needle-leaved share among the prepared core trees on unclassified/mixed forest-type cells (they carry finer evidence
    # such as NWI wetland classes); used instead of the climate prior for infill there when enough trees exist.
    pool = [t for t in (scene.get('vegetation') or {}).get('instances') or [] if t.get('forest_type_code', 255) in (0, 5, 255)]
    local_conifer_share = (sum(t.get('kind') == 'conifer' for t in pool) / len(pool)) if len(pool) >= 50 else None
    # Candidates: CHM tree tops (smoothed local maxima), tallest first; then a jittered fill grid.
    sm = ndimage.gaussian_filter(np.nan_to_num(chm, nan=0), 1.0)
    si, sj, sh, sr = segment_crowns(chm, canopy_free)
    seg_radius = {}
    for a, b, hh, rr in zip(si.tolist(), sj.tolist(), sh.tolist(), sr.tolist()):
        seg_radius[(a, b)] = (hh, rr)
    cand = [(si, sj)]
    step = 2  # 4 m fill lattice, jittered by the hash below
    fi, fj = np.nonzero(canopy_free[::step, ::step]); fi = fi * step; fj = fj * step
    order = np.argsort(-sm[fi, fj]); cand.append((fi[order], fj[order]))
    trees = []
    to_far = lambda ee, nn: math.hypot(max(w - ee, 0, ee - e), max(s - nn, 0, nn - n))
    for pass_index, (ci, cj) in enumerate(cand):
        for i, j in zip(ci.tolist(), cj.tolist()):
            if covered[i, j]:
                continue
            ee = float(grid.east[j] + (h01(i, j, 'x') - .5) * RES); nn = float(grid.north[i] + (h01(i, j, 'y') - .5) * RES)
            if road_clear is not None and not road_clear(ee, nn):
                continue
            height = float(min(60., max(MIN_CANOPY_M, chm[i, j] if np.isfinite(chm[i, j]) else MIN_CANOPY_M)))
            segmented = pass_index == 0
            if segmented:
                height = float(min(60., max(MIN_CANOPY_M, seg_radius[(i, j)][0])))
            key = f'{i}:{j}'
            lon, lat = grid.lonlat(ee, nn)
            code = climate.at(float(lon), float(lat))[0] if climate else 0
            model = profile(code, float(lat))
            fcode = forest.at(float(lon), float(lat)) if forest else 255
            frac = forest_conifer_fraction(fcode, model.get('conifer_fraction', .4))
            if fcode in (0, 5, 255) and local_conifer_share is not None:
                frac = local_conifer_share  # unclassified/mixed: needle-leaved share of the prepared trees (NWI, forest type)
            kind = 'conifer' if h01(key, 'kind') < frac else 'broadleaf'
            if kind == 'broadleaf' and (biome in TROPICAL or (palm_mask is not None and palm_mask[i, j])):
                pp = 0.
                if palm_mask is not None and palm_mask[i, j]:
                    pp = .9
                elif coast is not None:
                    dc = float(coast[i, j]); pp = .75 if dc < 250 else (.75 * (1 - (dc - 250) / 650) if dc < 900 else 0.)
                if pp and h01(key, 'palm') < pp:
                    kind = 'palm'
            band = 'core' if core[i, j] else ('near' if to_far(ee, nn) <= SHADOW_RING_M else 'far')
            reg = None
            if kind != 'palm' and not (palm_mask is not None and palm_mask[i, j]):
                reg = regional.pick(i, j, key, height, code or None)
                if reg:
                    kind = REGIONAL[reg]['kind']
            allo = crown_radius(kind, height, biome, REGIONAL[reg]['crown_shape'] if reg else None)
            if segmented and kind != 'palm':  # crown size from the CHM segment, bounded by allometry
                r = float(np.clip(1.1 * seg_radius[(i, j)][1], .45 * allo, 1.3 * allo))
            elif segmented:
                r = allo * (.8 + .4 * h01(key, 'r'))
            else:  # fill: broad (log-normal) crown-size distribution; smaller crowns are lower (suppressed stratum)
                from scipy.special import ndtri
                rel = float(np.clip(math.exp(-.25 + .35 * ndtri(min(max(h01(key, 'r'), 1e-4), 1 - 1e-4))), .35, 1.3))
                r = allo * rel; height *= min(1., .68 + .32 * rel)
            r_shape = r  # columnar crowns keep their own width; the spacing floor below only bounds the instance count
            r = max(r, MIN_SPACING_M[band] / .78)
            if reg:
                mesh = reg
            elif kind == 'palm':
                height = palm_height(height, key)
                mesh = palm_mesh(height, key, is_date(i, j))
            elif kind == 'conifer':
                mesh = conifer_mesh(height, key, biome in ('temperate', 'boreal', 'wetland', 'alpine'))
            else:
                mesh = broadleaf_mesh(height, key, biome)
            # Height variety: CHM is the canopy top; neighbours under it are a little lower.
            hj = height if segmented or kind == 'palm' else height * (.82 + .18 * h01(key, 'h'))
            stamp(covered, grid, ee, nn, (.85 if segmented else .72) * r)
            trees.append(dict(e=ee, n=nn, band=band, mesh=mesh, kind=kind, h=round(hj, 2), d=round(2 * (r_shape if reg and REGIONAL[reg]['crown_shape'] == 'columnar' else r), 2),
                              yaw=round(360 * h01(key, 'yaw'), 1), seed=h01(key, 'seed'), shade=1.0, seg=segmented))
    after = float((covered & canopy).sum() / max(1, canopy.sum()))
    after_core = float((covered & canopy & core).sum() / max(1, (canopy & core).sum()))
    # Budget: thin the far band first, then near (hash order), widening the kept crowns so canopy cover is preserved.
    thinned = {}
    for band in ('far', 'near'):
        excess = len(trees) - budget
        idx = [k for k, t in enumerate(trees) if t['band'] == band]
        if excess <= 0 or not idx:
            continue
        keep = max(.35, 1 - excess / len(idx)); grow = min(1.5, math.sqrt(1 / keep)); thinned[band] = round(keep, 3)
        out_trees = []
        for k, t in enumerate(trees):
            if t['band'] == band:
                if h01(t['e'], t['n'], 'thin') >= keep:
                    continue
                t['d'] = round(t['d'] * grow, 2)
            out_trees.append(t)
        trees = out_trees
    # Ground height for context bands from the actual context triangles (water / unsupported -> dropped).
    sampler = SurfaceSampler(scene)
    ctxi = [k for k, t in enumerate(trees) if t['band'] != 'core']
    if ctxi:
        z = sampler.sample(np.array([[trees[k]['e'], trees[k]['n']] for k in ctxi]))
        for k, zz in zip(ctxi, z):
            trees[k]['z'] = float(zz)
    trees = [t for t in trees if t['band'] == 'core' or math.isfinite(t.get('z', float('nan')))]
    for t in trees:
        mapped_palm = False
        if palm_mask is not None:  # explicit OSM palm areas (e.g. inland date-palm oases) keep their palms at any altitude
            pi_, pj_ = grid.ij(t['e'], t['n']); mapped_palm = 0 <= pi_ < grid.size and 0 <= pj_ < grid.size and bool(palm_mask[pi_, pj_])
        if t['kind'] == 'palm' and t['band'] != 'core' and t['z'] - sea_level > 120 and not mapped_palm:
            t['mesh'] = broadleaf_mesh(t['h'], f"{t['e']}:{t['n']}", biome); t['kind'] = 'broadleaf'
    colours = crown_colours(trees, CanopyImagery(scene), biome)
    prepare.last_trees = trees  # inspection hook (tests / previews)
    groups = {}
    for t in trees:
        groups.setdefault((t['mesh'], t['band']), []).append(t)
    out = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for (mesh, band), rows in sorted(groups.items()):
        arr = np.array([[t['e'], t['n'], t.get('z', np.nan) if band != 'core' else np.nan, t['yaw'], t['h'], t['d'], t['seed'], t['shade'], *t['rgb']] for t in rows], '<f4')
        blob = arr.tobytes(); sha = hashlib.sha256(blob).hexdigest()
        f = OUT_DIR / f'{sha[:20]}.bin'
        if not dry:
            f.write_bytes(blob)
        nh, nd = NATIVE[mesh]
        out.append(dict(mesh=MESH[mesh], key=mesh, band=band, file=f.relative_to(ROOT).as_posix(), sha256=sha, stride=STRIDE, count=len(rows),
                        cast_shadow=band != 'far', native_height_m=nh, native_crown_m=nd))
    counts = {b: sum(1 for t in trees if t['band'] == b) for b in ('core', 'near', 'far')}
    kinds = {k: sum(1 for t in trees if t['kind'] == k) for k in ('conifer', 'broadleaf', 'palm')}
    _, _, _, lai = BIOME_CROWNS.get(biome, BIOME_CROWNS['temperate'])
    spec = dict(schema_version=2, generator='tools/canopy_trees_v1.py', biome=biome, groups=out, counts=counts, kinds=kinds,
                canopy_fraction=round(float(canopy.sum() / max(1, inside.sum())), 4),
                canopy_cover_by_existing=round(before, 4), canopy_cover_after_infill=round(after, 4),
                core_canopy_cover_by_existing=round(before_core, 4), core_canopy_cover_after_infill=round(after_core, 4),
                replace_context_trees=True, core_species_remapped=remapped, budget=budget, thinned_keep_fraction=thinned,
                core_species_assigned=assigned,
                regional_species=dict(country=regional.country, trees=regional.counts, source='tools/regional_species_v1.py') if regional.on else None,
                palm_geometry='opaque_v2 (Nanite Foliage Voxelize, veg3)' if V2_PALMS else 'masked_cards_v1', local_conifer_share=None if local_conifer_share is None else round(local_conifer_share, 3), shadow_ring_m=SHADOW_RING_M, min_canopy_m=MIN_CANOPY_M, grid_m=RES, radius_m=radius,
                # v2: leaf colour is per crown (record columns 8-10, multiplier on the proxy's foliage texture); the scene
                # Tint stays neutral and its alpha carries the canopy leaf-area index for in-crown light extinction.
                leaf_tint=[1., 1., 1.], leaf_area_index=lai, crown_colours=colours,
                crown_segmentation=dict(tops=int(len(si)), segmented_crowns=sum(1 for t in trees if t.get('seg')),
                                        fill_crowns=sum(1 for t in trees if not t.get('seg')),
                                        median_crown_d_m=round(float(np.median([t['d'] for t in trees])) if trees else 0, 2)),
                treeless_guard=guard, core_lattice_replaced=len(replaced), core_lattice_restored=restored, core_lattice_stash=stash,
                scope='v2: crowns segmented from CHMv2 (tops = variable-window maxima, crown = watershed segment >= 2/3 top '
                      'height; lower strata fill the gaps); per-crown colour from the scene imagery where it resolves crowns, '
                      'otherwise a biome distribution. Canopy-cover-driven appearance infill from CHMv2 modelled canopy height (>= 3 m); positions, crown sizes and '
                      'species are plausible functional choices, not surveyed trees. Palms: tropical biome within ~900 m of the '
                      'coastline or OSM orchard/plantation/palm tags.')
    scene['canopy_trees_v1'] = spec
    if not dry:
        spec['written_keys'] = scene_io_v1.write_changed_keys(scene_path, scene, read_state,
                                                              inputs=('terrain', 'surroundings', 'ground_materials', 'origin'))
    return {k: v for k, v in spec.items() if k not in ('groups', 'scope')}


def main():
    p = argparse.ArgumentParser(); p.add_argument('scenes', nargs='+'); p.add_argument('--budget', type=int, default=250000)
    p.add_argument('--dry-run', action='store_true'); a = p.parse_args()
    for s in a.scenes:
        print(s, json.dumps(prepare(s, a.budget, a.dry_run)))


if __name__ == '__main__':
    main()
