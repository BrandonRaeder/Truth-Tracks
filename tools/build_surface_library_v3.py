"""Build library_v3.json, ATTRIBUTION.md, the contact sheet and the fetch report.

Reads the verified files produced by tools/fetch_surface_library_v3.py (manifest +
API cache) and the hash-locked v1/v2 provenance in data/assets/surfaces/.  Writes only:
  data/assets/surfaces_v3/library_v3.json
  data/assets/surfaces_v3/ATTRIBUTION.md
  reports/screenshots/progress/surface_library_v3.png
  reports/surface_library_v3_fetch_v1.json
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = 20000 * 20000
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import fetch_surface_library_v3 as F  # noqa: E402

OUT = F.OUT
SURF = ROOT / 'data/assets/surfaces'
KEYMAP = {'albedo': 'color', 'normal': 'normal', 'roughness': 'roughness', 'ao': 'ao', 'displacement': 'height'}
NEUTRAL_CLASSES = {'asphalt', 'concrete', 'paving', 'snow_ice'}  # colour cast is a defect only for nominally neutral surfaces

BIOMES = ['tropical_rainforest', 'tropical_savanna', 'arid_desert', 'mediterranean', 'temperate', 'boreal', 'arctic_tundra', 'alpine', 'wetland']
CLASSES = ['grass', 'dry_grass', 'forest_floor', 'soil', 'sand', 'rock', 'snow_ice', 'gravel', 'asphalt', 'concrete', 'paving', 'mud_wetland',
           'crop_green', 'crop_bare', 'pasture']
SPECIAL = ['paddy', 'vineyard', 'orchard', 'tea_plantation', 'palm_plantation', 'salt_pan', 'quarry', 'golf', 'cemetery', 'airfield', 'mangrove', 'bog', 'tundra']
BIOME_PARENT = {'tropical_rainforest': 'tropical_savanna', 'tropical_savanna': 'mediterranean', 'arid_desert': 'mediterranean',
                'mediterranean': 'temperate', 'boreal': 'temperate', 'arctic_tundra': 'boreal', 'alpine': 'boreal', 'wetland': 'temperate',
                'temperate': None}
CLASS_FALLBACK = {'dry_grass': 'grass', 'pasture': 'grass', 'crop_green': 'grass', 'crop_bare': 'soil', 'mud_wetland': 'soil',
                  'forest_floor': 'soil', 'gravel': 'rock', 'paving': 'concrete', 'asphalt': 'concrete', 'snow_ice': 'rock', 'sand': 'soil',
                  'special:paddy': 'mud_wetland', 'special:vineyard': 'crop_bare', 'special:orchard': 'pasture',
                  'special:tea_plantation': 'crop_bare', 'special:palm_plantation': 'forest_floor', 'special:salt_pan': 'sand',
                  'special:quarry': 'gravel', 'special:golf': 'grass', 'special:cemetery': 'grass', 'special:airfield': 'concrete',
                  'special:mangrove': 'mud_wetland', 'special:bog': 'mud_wetland', 'special:tundra': 'forest_floor', 'special': 'soil'}

# Ordered, biome-specific lists.  Anything absent resolves through BIOME_PARENT, then the
# default biome (temperate, which defines every class), then CLASS_FALLBACK.
PALETTE = {
    'temperate': {
        'grass': ['leafy_grass', 'Grass004', 'sparse_grass'], 'dry_grass': ['grass_ground', 'forrest_ground_01', 'withered_grass'],
        'forest_floor': ['leaves_forest_ground', 'forest_leaves_03', 'forest_ground_05', 'forest_leaves_02'],
        'soil': ['brown_mud_dry', 'forest_ground_06'], 'sand': ['dense_sand', 'sand_02'], 'rock': ['rock_face_03', 'mossy_rock', 'rock_01'],
        'snow_ice': ['snow_02', 'snow_01'], 'gravel': ['gravel_stones', 'clean_pebbles'],
        'asphalt': ['clean_asphalt', 'Asphalt020L', 'asphalt_02'],
        'concrete': ['gravel_embedded_concrete', 'concrete_floor_03', 'cracked_concrete', 'concrete_floor_01'],
        'paving': ['concrete_tiles_02', 'interlocking_concrete_pavers', 'herringbone_brick_02', 'cobblestone_pavement'],
        'mud_wetland': ['brown_mud_03', 'Ground106'],
        'crop_green': ['Grass004', 'sparse_grass'], 'crop_bare': ['farm_furrows', 'farm_soil', 'dry_mud_field_001'],
        'pasture': ['leafy_grass', 'grass_ground'],
        'special:paddy': ['brown_mud_03', 'Ground106'], 'special:vineyard': ['raked_dirt', 'dry_mud_field_001'],
        'special:orchard': ['sparse_grass', 'raked_dirt'], 'special:tea_plantation': ['red_laterite_soil_stones', 'forest_ground_06'],
        'special:palm_plantation': ['red_laterite_soil_stones', 'ScatteredLeaves009'], 'special:salt_pan': ['mud_cracked_dry_riverbed_002'],
        'special:quarry': ['rocks_ground_09', 'gravel_stones'], 'special:golf': ['Grass001', 'Grass004'],
        'special:cemetery': ['Grass004', 'Grass001', 'gravel_stones'], 'special:airfield': ['Asphalt020L', 'gravel_embedded_concrete', 'clean_asphalt'],
        'special:mangrove': ['roots', 'coral_mud_01', 'mud_forest'], 'special:bog': ['Moss001', 'forest_leaves_02', 'Ground106'],
        'special:tundra': ['Moss001', 'Ground037', 'forrest_ground_01'],
    },
    'tropical_rainforest': {
        'grass': ['Grass004', 'leafy_grass'], 'forest_floor': ['mud_forest', 'ScatteredLeaves009', 'forest_leaves_02'],
        'soil': ['red_laterite_soil_stones', 'forest_ground_06'], 'sand': ['Ground052', 'coast_sand_03'],
        'rock': ['mossy_rock', 'dark_rock'], 'gravel': ['coral_gravel', 'clean_pebbles'], 'mud_wetland': ['mud_forest', 'coral_mud_01'],
        'crop_bare': ['red_laterite_soil_stones', 'farm_furrows'], 'pasture': ['leafy_grass', 'sparse_grass'],
        'special:paddy': ['brown_mud_03', 'coral_mud_01'], 'special:palm_plantation': ['ScatteredLeaves009', 'red_laterite_soil_stones', 'mud_forest'],
        'special:tea_plantation': ['red_laterite_soil_stones', 'mud_forest'], 'special:mangrove': ['roots', 'coral_mud_01', 'mud_forest'],
    },
    'tropical_savanna': {
        'grass': ['sparse_grass'], 'dry_grass': ['withered_grass', 'grass_ground'], 'forest_floor': ['forrest_ground_01', 'leaves_forest_ground'],
        'soil': ['red_laterite_soil_stones', 'cracked_red_ground'], 'sand': ['red_sand', 'dense_sand', 'Ground052'],
        'rock': ['tiger_rock', 'rock_pitted_mossy'], 'gravel': ['gravelly_sand', 'rocky_trail'], 'asphalt': ['asphalt_04', 'clean_asphalt'],
        'crop_bare': ['dry_mud_field_001', 'red_laterite_soil_stones'], 'crop_green': ['sparse_grass'], 'pasture': ['withered_grass', 'sparse_grass'],
        'special:paddy': ['brown_mud_03'],
    },
    'arid_desert': {
        'grass': ['sparse_grass'], 'dry_grass': ['withered_grass'], 'soil': ['dry_ground_01', 'cracked_red_ground'],
        'sand': ['red_sand', 'dense_sand'], 'rock': ['cliff_side', 'worn_rock_natural_01', 'rock_pitted_mossy', 'tiger_rock'],
        'gravel': ['gravelly_sand', 'rocky_trail'], 'asphalt': ['asphalt_04', 'clean_asphalt'], 'concrete': ['concrete_floor_03', 'gravel_embedded_concrete'],
        'mud_wetland': ['dry_mud_field_001', 'brown_mud_03'], 'crop_bare': ['dry_mud_field_001', 'farm_furrows'], 'crop_green': ['sparse_grass'],
        'pasture': ['withered_grass'], 'special:salt_pan': ['mud_cracked_dry_riverbed_002'], 'special:vineyard': ['dry_mud_field_001', 'raked_dirt'],
    },
    'mediterranean': {
        'grass': ['sparse_grass', 'leafy_grass'], 'dry_grass': ['withered_grass', 'grass_ground'],
        'forest_floor': ['forrest_sand_01', 'forest_leaves_03'], 'soil': ['cracked_red_ground', 'dry_ground_01'],
        'sand': ['dense_sand', 'sand_02', 'coast_sand_03'], 'rock': ['marble_rock_01', 'worn_rock_natural_01'], 'gravel': ['rocky_trail', 'gravelly_sand'],
        'asphalt': ['clean_asphalt', 'asphalt_04'], 'concrete': ['concrete_floor_03', 'gravel_embedded_concrete'],
        'paving': ['cobblestone_pavement', 'concrete_tiles_02'], 'crop_bare': ['dry_mud_field_001', 'farm_furrows'], 'pasture': ['sparse_grass', 'withered_grass'],
        'special:vineyard': ['raked_dirt', 'dry_mud_field_001'], 'special:orchard': ['raked_dirt', 'sparse_grass'],
    },
    'boreal': {
        'grass': ['sparse_grass', 'leafy_grass'], 'forest_floor': ['forrest_ground_03', 'Moss001', 'forrest_sand_01', 'Ground037'],
        'soil': ['forest_ground_06', 'brown_mud_dry'], 'rock': ['lichen_rock', 'rock_01', 'mossy_rock'], 'snow_ice': ['snow_02', 'snow_01', 'Snow006'],
        'gravel': ['rocky_trail', 'clean_pebbles'], 'mud_wetland': ['Ground106', 'brown_mud_03'], 'crop_bare': ['farm_soil', 'farm_furrows'],
        'pasture': ['sparse_grass', 'leafy_grass'], 'special:bog': ['Moss001', 'Ground106', 'forest_leaves_02'],
    },
    'arctic_tundra': {
        'grass': ['sparse_grass'], 'dry_grass': ['withered_grass', 'forrest_ground_01'], 'forest_floor': ['Moss001', 'Ground037'],
        'soil': ['forest_ground_06', 'brown_mud_dry'], 'rock': ['lichen_rock', 'dark_rock'], 'snow_ice': ['snow_02', 'snow_04', 'Snow006'],
        'gravel': ['gravel_stones', 'clean_pebbles'], 'mud_wetland': ['Ground106'], 'pasture': ['sparse_grass'],
        'special:tundra': ['Moss001', 'Ground037', 'snow_04'], 'special:bog': ['Moss001', 'Ground106'],
    },
    'alpine': {
        'grass': ['sparse_grass', 'leafy_grass'], 'dry_grass': ['withered_grass'], 'forest_floor': ['forrest_ground_03'],
        'soil': ['brown_mud_dry'], 'rock': ['rock_01', 'lichen_rock', 'dark_rock', 'marble_rock_01'], 'snow_ice': ['snow_02', 'snow_01', 'Snow006'],
        'gravel': ['rocky_trail', 'gravel_stones'], 'pasture': ['sparse_grass', 'leafy_grass'], 'special:tundra': ['Moss001', 'Ground037'],
    },
    'wetland': {
        'grass': ['leafy_grass', 'Ground037'], 'forest_floor': ['forest_leaves_02', 'Moss001'], 'soil': ['forest_ground_06'],
        'rock': ['mossy_rock'], 'gravel': ['clean_pebbles'], 'sand': ['sand_02'],
        'mud_wetland': ['brown_mud_03', 'Ground106', 'mud_forest', 'coral_mud_01'], 'pasture': ['leafy_grass'],
        'special:bog': ['Moss001', 'forest_leaves_02', 'Ground106'], 'special:paddy': ['brown_mud_03', 'Ground106'],
        'special:mangrove': ['roots', 'coral_mud_01', 'mud_forest'],
    },
}
OVERLAYS = {'volcanic': {'soil': ['burned_ground_01'], 'rock': ['dark_rock'], 'gravel': ['Gravel024'], 'sand': ['Gravel024'],
                         '_note': 'Regional overlay (not a climate biome): apply where geology says basaltic/volcanic; no true black volcanic soil/sand scan was found in CC0 sources, so these are proxies.'}}

# Suggested calibration target, linear-sRGB luminance (approximate broadband/visible albedo of
# the real surface; generic literature ranges, not measured for these specific scans).
TARGET_ALBEDO = {
    ('grass', None): 0.10, ('dry_grass', None): 0.20, ('forest_floor', None): 0.08, ('forest_floor', 'moss'): 0.09,
    ('forest_floor', 'needles_on_sand'): 0.14, ('soil', None): 0.12, ('soil', 'dark_humus'): 0.06, ('soil', 'red_laterite'): 0.15,
    ('soil', 'pale_calcareous_arid'): 0.30, ('soil', 'volcanic_dark_proxy'): 0.05, ('soil', 'red_clay_terra_rossa'): 0.17,
    ('sand', None): 0.32, ('sand', 'white_coral_beach'): 0.50, ('sand', 'red_desert'): 0.30, ('sand', 'dark_coastal'): 0.18,
    ('rock', None): 0.22, ('rock', 'basalt_volcanic'): 0.08, ('rock', 'sandstone_yellow'): 0.30, ('rock', 'limestone_pale'): 0.40,
    ('rock', 'granite_grey'): 0.25, ('snow_ice', None): 0.80, ('snow_ice', 'trampled'): 0.65, ('snow_ice', 'patchy_over_soil'): 0.40,
    ('snow_ice', 'icy_compacted'): 0.45, ('gravel', None): 0.20, ('gravel', 'black_volcanic'): 0.07, ('gravel', 'coral_coastal'): 0.35,
    ('asphalt', None): 0.07, ('asphalt', 'weathered_dry'): 0.12, ('concrete', None): 0.30, ('paving', None): 0.25,
    ('mud_wetland', None): 0.07, ('crop_bare', None): 0.10, ('crop_bare', 'harvested_dry_field'): 0.20, ('vineyard_orchard', None): 0.15,
    ('mangrove', None): 0.07, ('quarry', None): 0.28, ('salt_pan', None): 0.65, ('golf', None): 0.10, ('macro_variation', None): None,
}


def srgb_to_linear_lut():
    x = np.arange(256) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


LUT = srgb_to_linear_lut()


def albedo_stats(path):
    im = Image.open(path).convert('RGB')
    w, h = im.size
    if w > 2048:
        im = im.resize((2048, 2048 * h // w), Image.BOX)  # box filter keeps the mean
    a = LUT[np.asarray(im)]
    lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mean = a.reshape(-1, 3).mean(0)
    med = float(np.median(lum))
    p5, p95 = np.percentile(lum, [5, 95])
    n = 16
    bh, bw = lum.shape[0] // n, lum.shape[1] // n
    blocks = lum[:bh * n, :bw * n].reshape(n, bh, n, bw).mean((1, 3))
    block_cv = float(blocks.std() / max(blocks.mean(), 1e-6))
    dark_frac = float((lum < 0.25 * med).mean())
    chroma = mean / max(mean.mean(), 1e-6)
    return {'mean_linear_rgb': [round(float(v), 5) for v in mean], 'mean_linear_luminance': round(float(lum.mean()), 5),
            'median_luminance': round(med, 5), 'p05_luminance': round(float(p5), 5), 'p95_luminance': round(float(p95), 5),
            'contrast_p95_p05': round(float(p95 / max(p5, 1e-4)), 2), 'macro_block_cv': round(block_cv, 4),
            'dark_fraction_lt_quarter_median': round(dark_frac, 4), 'chromaticity_rgb_over_mean': [round(float(v), 3) for v in chroma],
            'warmth_r_over_b': round(float(mean[0] / max(mean[2], 1e-6)), 3)}


def flags_for(cls, s):
    f = []
    if s['contrast_p95_p05'] > 12:
        f.append('very_high_contrast')
    if s['dark_fraction_lt_quarter_median'] > 0.06:
        f.append('baked_shadow_or_deep_occlusion')
    if s['macro_block_cv'] > 0.12:
        f.append('macro_nonuniform_lighting_or_tint')
    if cls in NEUTRAL_CLASSES and s['warmth_r_over_b'] > 1.25:
        f.append('warm_colour_cast_neutralise')
    if cls in NEUTRAL_CLASSES and s['warmth_r_over_b'] < 0.85:
        f.append('cool_colour_cast_neutralise')
    return f


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def target_for(cls, variant):
    return TARGET_ALBEDO.get((cls, variant), TARGET_ALBEDO.get((cls, None)))


def build():
    manifest = json.loads((OUT / '_fetch_manifest.json').read_text(encoding='utf-8'))
    by_asset = {}
    for f in manifest['files']:
        by_asset.setdefault(f['asset'], {})[KEYMAP[f['map']]] = {k: v for k, v in f.items() if k not in ('asset', 'map')}
    acg = {a['assetId']: a for a in json.loads((F.CACHE / 'ambientcg_materials.json').read_text(encoding='utf-8'))['foundAssets']}
    assets = {}
    for source, aid, cls, variant, biomes, override, note in F.SELECTION:
        files = by_asset[aid]
        if source == 'polyhaven':
            info = json.loads((F.CACHE / f'polyhaven_info_{aid}.json').read_text(encoding='utf-8'))
            tile = [round(d / 1000, 4) for d in info['dimensions']]
            rec = {'source': 'polyhaven', 'url': 'https://polyhaven.com/a/' + aid, 'license': 'CC0-1.0', 'license_url': 'https://polyhaven.com/license',
                   'author': info.get('authors', {}), 'tags': info.get('tags', []), 'source_category': info.get('category'),
                   'creation_method': 'scan (Poly Haven photogrammetry/photo)', 'description': info.get('description'),
                   'tile_size_assumed': False}
        else:
            a = acg[aid]
            tile = [a['dimensionX'] / 100, a['dimensionY'] / 100] if a['dimensionX'] else [2.0, 2.0]
            rec = {'source': 'ambientcg', 'url': a['shortLink'], 'license': 'CC0-1.0', 'license_url': 'https://docs.ambientcg.com/license/',
                   'author': {'Lennart Demes (ambientCG)': 'All'}, 'tags': [t for t in a['tags'] if not t[0].isdigit()],
                   'source_category': a['displayCategory'], 'creation_method': a['creationMethod'], 'tile_size_assumed': not a['dimensionX']}
        rec.update({'id': aid, 'class': cls, 'variant': variant, 'biome_hints': biomes, 'note': note, 'reused_v1': False, 'tier': F.tier_for(cls, override),
                    'files': files, 'normal_convention': 'dx', 'tile_m': tile[0], 'tile_size_m': tile})
        assets[aid] = rec
    for aid, cls, variant, prov_name, role in F.REUSE:
        prov = json.loads((SURF / prov_name).read_text(encoding='utf-8'))
        mat = next(m for m in prov['materials'].values() if m['asset'] == aid)
        files = {}
        for ch, f in mat['files'].items():
            digest = sha256(ROOT / f['path'])
            if digest != f['sha256']:
                raise ValueError('hash-locked file changed: ' + f['path'])
            files[ch] = {'path': f['path'], 'source_url': f['source_url'], 'md5': f.get('md5'), 'sha256': digest, 'bytes': f['bytes'],
                         'resolution': f['resolution'], 'format': 'png', 'colorspace': f['color_space'],
                         'normal_convention': 'DirectX' if ch == 'normal' else None}
        files.update(by_asset.get(aid, {}))  # ao / height supplement
        info = json.loads((F.CACHE / f'polyhaven_info_{aid}.json').read_text(encoding='utf-8')) if (F.CACHE / f'polyhaven_info_{aid}.json').exists() else {}
        if not info:
            info = json.loads(F._get('https://api.polyhaven.com/info/' + aid))
            (F.CACHE / f'polyhaven_info_{aid}.json').write_text(json.dumps(info), encoding='utf-8')
        tile = [round(d, 4) for d in mat['dimensions_m']]
        assets[aid] = {'source': 'polyhaven', 'url': mat['source'], 'license': 'CC0-1.0', 'license_url': 'https://polyhaven.com/license',
                       'author': mat.get('authors', {}), 'tags': info.get('tags', []), 'source_category': info.get('category'),
                       'creation_method': 'scan (Poly Haven photogrammetry/photo)', 'description': info.get('description'), 'tile_size_assumed': False,
                       'id': aid, 'class': cls, 'variant': variant, 'biome_hints': [], 'note': 'reused in place from data/assets/surfaces (hash verified)',
                       'reused_v1': True, 'tier': mat['files']['color']['resolution'], 'files': files, 'normal_convention': 'dx',
                       'tile_m': tile[0], 'tile_size_m': tile}
    for aid, rec in assets.items():
        s = albedo_stats(ROOT / rec['files']['color']['path'])
        rec.update(s)
        rec['albedo_flags'] = flags_for(rec['class'], s)
        t = target_for(rec['class'], rec['variant'])
        rec['target_albedo'] = t
        rec['target_albedo_gain'] = round(t / s['mean_linear_luminance'], 3) if t else None
        if rec['class'] in NEUTRAL_CLASSES:
            m = np.array(s['mean_linear_rgb'])
            rec['neutralise_rgb_gain'] = [round(float(v), 3) for v in (m.mean() / m)]
        print(aid, rec['class'], s['mean_linear_rgb'], rec['albedo_flags'], flush=True)
    return assets, manifest


def resolve(biome, cls):
    seen, key = [], cls
    while key:
        b = biome
        while b:
            if key in PALETTE.get(b, {}):
                src = 'biome' if (b == biome and key == cls) else (f'parent:{b}' if key == cls else f'class_fallback:{key}@{b}')
                return PALETTE[b][key], src
            b = BIOME_PARENT.get(b)
        seen.append(key)
        key = CLASS_FALLBACK.get(key)
    raise KeyError((biome, cls, seen))


def contact_sheet(assets, path):
    order = CLASSES[:12] + ['crop_bare', 'vineyard_orchard', 'mangrove', 'quarry', 'salt_pan', 'golf', 'macro_variation']
    tile, pad, label_h, cols = 200, 6, 46, 10
    rows = []
    for cls in order:
        ids = [a for a, r in assets.items() if r['class'] == cls]
        for i in range(0, len(ids), cols):
            rows.append((cls if i == 0 else '', ids[i:i + cols]))
    head = 30
    W = 150 + cols * (tile + pad)
    H = head + len(rows) * (tile + label_h + pad)
    sheet = Image.new('RGB', (W, H), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 12)
        bold = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', 14)
    except OSError:
        font = bold = ImageFont.load_default()
    d.text((8, 8), 'TruthTracks surface library v3 - albedo swatches (centre crop ~1/3 of tile, sRGB as authored; * = reused v1, ! = albedo flag)', fill=(230, 230, 230), font=bold)
    y = head
    for cls, ids in rows:
        d.text((8, y + tile // 2 - 8), cls, fill=(255, 210, 120), font=bold)
        x = 150
        for aid in ids:
            r = assets[aid]
            im = Image.open(ROOT / r['files']['color']['path']).convert('RGB')
            w, h = im.size
            c = w // 3
            im = im.crop((w // 2 - c // 2, h // 2 - c // 2, w // 2 + c // 2, h // 2 + c // 2)).resize((tile, tile), Image.LANCZOS)
            sheet.paste(im, (x, y))
            mark = ('*' if r['reused_v1'] else '') + ('!' if r['albedo_flags'] else '')
            d.text((x, y + tile + 2), f"{aid[:30]}{mark}", fill=(240, 240, 240), font=font)
            d.text((x, y + tile + 16), f"{r['variant'][:30]} {r['tile_m']:.1f}m", fill=(170, 200, 255), font=font)
            hints = ','.join(b.replace('tropical_', 'trop_').replace('_desert', '').replace('arctic_', '')[:9] for b in r['biome_hints'][:3])
            d.text((x, y + tile + 30), hints[:34], fill=(160, 160, 160), font=font)
            x += tile + pad
        y += tile + label_h + pad
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, optimize=True)


def main():
    assets, manifest = build()
    used = {a for b in PALETTE.values() for l in b.values() for a in l} | {a for o in OVERLAYS.values() for k, l in o.items() if k[0] != '_' for a in l}
    missing = used - set(assets)
    if missing:
        raise ValueError('palette references unknown assets ' + str(missing))
    keys = CLASSES + ['special:' + s for s in SPECIAL]
    matrix, resolved = {}, {}
    for b in BIOMES:
        matrix[b], resolved[b] = {}, {}
        for k in keys:
            lst, src = resolve(b, k)
            matrix[b][k] = src
            resolved[b][k] = lst
    library = {
        'schema': 'truthtracks.surface_library.v3', 'generated_utc': datetime.now(timezone.utc).isoformat(),
        'notes': ['All assets CC0-1.0 (Poly Haven, ambientCG). Paths are project-relative, forward slashes.',
                  'files keys: color (sRGB), normal (DirectX / dx, linear), roughness, optional ao, height (displacement).',
                  'mean_linear_rgb is the mean of sRGB-decoded colour-map pixels (appearance statistic, not measured albedo).',
                  'target_albedo is a suggested linear luminance for the real surface (generic literature ranges); target_albedo_gain = target / measured mean luminance.',
                  'Reused v1 assets point at data/assets/surfaces/... (hash-locked, verified); their ao/height supplements live in surfaces_v3.'],
        'assets': assets,
        'palette': PALETTE,
        'fallback': {'biome': {b: p for b, p in BIOME_PARENT.items() if p}, 'class': CLASS_FALLBACK, 'default_biome': 'temperate',
                     'resolution_order': 'palette[biome][class] -> walk fallback.biome parents -> default_biome -> repeat with fallback.class[class]',
                     'doc': 'Every biome x class (and special:<use>) resolves: temperate (default) defines all classes and specials.'},
        'overlays': OVERLAYS,
        'macro_variation': [a for a, r in assets.items() if r['class'] == 'macro_variation'],
        'resolved': resolved, 'resolved_source': matrix,
    }
    (OUT / 'library_v3.json').write_text(json.dumps(library, indent=1), encoding='utf-8')
    write_attribution(assets)
    contact_sheet(assets, ROOT / 'reports/screenshots/progress/surface_library_v3.png')
    write_report(assets, manifest, matrix)


def write_attribution(assets):
    lines = ['# Surface library v3 - attribution', '',
             'All textures below are released under **CC0 1.0** (public domain dedication); attribution is not legally required but is given here.',
             '- Poly Haven: https://polyhaven.com/license', '- ambientCG: https://docs.ambientcg.com/license/ (created by Lennart Demes)', '',
             '| asset | class / variant | source | authors | url |', '|---|---|---|---|---|']
    for aid, r in sorted(assets.items(), key=lambda kv: (kv[1]['class'], kv[0])):
        lines.append(f"| {aid} | {r['class']} / {r['variant']} | {r['source']} | {', '.join(r['author'])} | {r['url']} |")
    (OUT / 'ATTRIBUTION.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_report(assets, manifest, matrix):
    report_extra = json.loads((OUT / 'scatter_mesh_research_v3.json').read_text(encoding='utf-8'))
    counts = {}
    for r in assets.values():
        counts[r['class']] = counts.get(r['class'], 0) + 1
    biome_specific = {b: sum(1 for v in m.values() if v == 'biome') for b, m in matrix.items()}
    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(), 'tool': 'tools/fetch_surface_library_v3.py + tools/build_surface_library_v3.py',
        'library': 'data/assets/surfaces_v3/library_v3.json', 'attribution': 'data/assets/surfaces_v3/ATTRIBUTION.md',
        'contact_sheet': 'reports/screenshots/progress/surface_library_v3.png',
        'assets_total': len(assets), 'assets_new': sum(1 for r in assets.values() if not r['reused_v1']),
        'assets_reused_v1': sum(1 for r in assets.values() if r['reused_v1']), 'assets_per_class': counts,
        'files_new': len(manifest['files']), 'download_bytes': manifest['download_bytes'],
        'bytes_on_disk_new': sum(f['bytes'] for f in manifest['files']), 'budget_bytes': manifest['budget_bytes'],
        'coverage_matrix': matrix, 'biome_specific_entries_per_biome': biome_specific,
        'albedo_flags': {a: {'flags': r['albedo_flags'], 'mean_linear_rgb': r['mean_linear_rgb'], 'warmth_r_over_b': r['warmth_r_over_b'],
                             'contrast_p95_p05': r['contrast_p95_p05']} for a, r in assets.items() if r['albedo_flags']},
        'tile_size_assumed': [a for a, r in assets.items() if r['tile_size_assumed']],
        'procedural_not_scan': [a for a, r in assets.items() if r['creation_method'] == 'PBRProcedural'],
    }
    report.update(report_extra)
    (ROOT / 'reports/surface_library_v3_fetch_v1.json').write_text(json.dumps(report, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
