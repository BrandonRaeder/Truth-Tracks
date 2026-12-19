"""MIT. Resolve each scene's surface classes to imported CC0 library textures (biome-aware).

Fills ground_materials.surface_classes_v3.classes[i] with color/normal/roughness package
paths, tile size, measured mean albedo and an albedo scale that maps the scan's mean
luminance to the class target albedo (hue preserved). Resolution order per class:
palette[biome][class] -> parent biomes -> default biome -> class fallback chain.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys as _sys; _sys.path.insert(0, str(ROOT / 'tools'))
CLASSES = ['grass', 'dry_grass', 'forest_floor', 'soil', 'sand', 'rock', 'snow_ice', 'gravel', 'asphalt', 'concrete',
           'paving', 'mud_wetland', 'crop_green', 'crop_bare', 'pasture', 'special']
DEFAULT_TARGET = {'grass': .17, 'dry_grass': .24, 'forest_floor': .10, 'soil': .17, 'sand': .34, 'rock': .2, 'snow_ice': .8, 'gravel': .22,
                  'asphalt': .08, 'concrete': .3, 'paving': .25, 'mud_wetland': .1, 'crop_green': .16, 'crop_bare': .17, 'pasture': .18, 'special': .18}


def luminance(rgb):
    return .2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2]


# Urban hardscape reads best with smooth slab/tile scans; prefer them when imported (warmth is neutralised by gains).
PREFER = {'concrete': ['concrete_floor_01', 'concrete_floor_03'], 'paving': ['concrete_tiles_02', 'interlocking_concrete_pavers'],
          'crop_green': ['farm_furrows', 'farm_soil']}  # soil shows between crop rows; green comes from scatter + tint


# Biome-specific preferences (e.g. temperate summer litter: neutral brown, not orange autumn leaves).
# Alpine rock: the rugged rock-face scan (the legacy rock layer) - rock_01 is a smooth weathered slab that reads as clay
# on cliffs and loses its relief within ~100 m.
PREFER_BIOME = {('temperate', 'forest_floor'): ['forest_ground_05', 'forrest_ground_03'], ('alpine', 'rock'): ['rock_face_03']}
# Neutralise the scan hue (grey mean) where the preferred scan is warmer than the regional rock; imagery tint supplies colour.
NEUTRALISE_BIOME = {('alpine', 'rock')}


# Scan hue follows the imagery: a library scan (e.g. red dune sand bound to 'sand', lime lawn bound to 'grass') keeps its
# pattern and luminance but its mean chromaticity moves this far toward the class's clean imagery median, so a white
# clay pan, tan prairie or brown tundra never takes the scan's own colour near the camera. Classes whose imagery is not
# the ground (canopy over litter) or is sub-resolution (thin paved/hard surfaces) keep the scan hue.
HUE_FROM_IMAGERY = 0.75
HUE_KEEP_SCAN = {'forest_floor', 'asphalt', 'concrete', 'paving'}


def imagery_hue_gain(entry, mean, cls, min_pixels=200):
    cal = entry.get('tint_calibration') or {}
    obs = cal.get('observed_median_linear_rgb')
    if cls in HUE_KEEP_SCAN or not obs or (cal.get('clean_pixels') or 0) < min_pixels or min(mean) <= 0:
        return None
    lo, lm = luminance(obs), luminance(mean)
    if lo <= 1e-4 or lm <= 1e-4:
        return None
    # per-channel gain taking the scan chromaticity (rgb / luminance) to the observed one, partially and bounded
    g = [min(3.0, max(1 / 3.0, (o / lo) / max(m / lm, 1e-4))) ** HUE_FROM_IMAGERY for o, m in zip(obs, mean)]
    k = lm / max(luminance([m * gi for m, gi in zip(mean, g)]), 1e-6)  # luminance-neutral
    return [gi * k for gi in g]


def resolve(library, imports, biome, cls):
    for asset in PREFER_BIOME.get((biome, cls), []):
        if asset in imports:
            return asset, biome, cls
    for asset in PREFER.get(cls, []):
        if asset in imports:
            return asset, biome, cls
    palette = library.get('palette', {}); fallback = library.get('fallback', {})
    biomes, seen = [], set(); b = biome
    while b and b not in seen:
        biomes.append(b); seen.add(b); b = fallback.get('biome', {}).get(b)
    biomes.append(fallback.get('default_biome', 'temperate'))
    classes, c = [], cls
    while c and c not in classes:
        classes.append(c); c = fallback.get('class', {}).get(c)
    for c in classes:
        for b in biomes:
            for asset in palette.get(b, {}).get(c, []):
                if asset in imports:
                    return asset, b, c
    raise KeyError(f'No imported asset resolves {biome}/{cls}')


def bind(scene_path, library, imports):
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    result = bind_spec(scene['ground_materials']['surface_classes_v3'], library, imports)
    try:
        import assign_biome_trees_v1
        assign_biome_trees_v1.assign(scene, scene['ground_materials']['surface_classes_v3'].get('biome', 'temperate'))
    except ImportError:
        pass
    try:
        import water_depth_fade_v1
        water_depth_fade_v1.apply(scene)
    except ImportError:
        pass
    try:  # satellite-derived seabed where no measured bathymetry exists (re-caps the wave fade itself)
        import prepare_satellite_bathymetry_v1
        print(json.dumps(prepare_satellite_bathymetry_v1.apply(scene, Path(scene_path).stem)))
    except ValueError as error:
        scene.pop('satellite_bathymetry_v1', None); print(f'satellite bathymetry skipped: {error}')
    try:  # water v2: context-ring ocean partition/seabed + surf foam (after the satellite seabed it extends)
        import prepare_water_v2
        print(json.dumps(prepare_water_v2.apply(scene, Path(scene_path).stem)))
    except Exception as error:  # never block the binder: the scene keeps the stored context water
        scene.pop('water_v2', None); print(f'water v2 skipped: {error}')
    try:  # inland water v3: shaped banks, sloped rivers, inferred stream widths, shore sedge, context-ring lakes
        import prepare_inland_water_v3
        result_v3 = prepare_inland_water_v3.apply(scene, Path(scene_path).stem)
        print(json.dumps({'inland_water_v3_surfaces': len((result_v3.get('inland_water_v3') or {}).get('surfaces', []))
                          if isinstance(result_v3.get('inland_water_v3'), dict) else result_v3.get('inland_water_v3')}))
    except Exception as error:  # never block the binder
        scene.pop('inland_water_v3', None); print(f'inland water v3 skipped: {error}')
    try:  # inland water v4: imagery/climate water optics, river flow fields (v3 flow lines), wetland reeds
        import prepare_inland_water_v4
        result_v4 = prepare_inland_water_v4.apply(scene, Path(scene_path).stem)
        print(json.dumps({'inland_water_v4_optics': (result_v4.get('inland_water_v4') or {}).get('optics_count')
                          if isinstance(result_v4.get('inland_water_v4'), dict) else result_v4.get('inland_water_v4')}))
    except Exception as error:  # never block the binder
        scene.pop('inland_water_v4', None); print(f'inland water v4 skipped: {error}')
    context = (scene.get('surroundings') or {}).get('surface_classes_v3')
    if context:
        bind_spec(context, library, imports)
    Path(scene_path).write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
    try:  # street surfaces v2.1: slab-joint orientation field for paved ground (sidecar keyed by the tint sha256)
        import ground_paving_v1
        ground_paving_v1.main([scene_path])
    except Exception as error:  # never block the binder
        print(f'ground paving v1 skipped: {error!r}')
    return result


def bind_spec(spec, library, imports):
    biome = spec.get('biome', 'temperate')
    special = spec.get('special_use')
    resolved = []
    for i, cls in enumerate(CLASSES):
        entry = spec['classes'][i] if i < len(spec['classes']) else {'name': cls}
        key = f'special:{special}' if cls == 'special' and special else cls
        try:
            asset, used_biome, used_class = resolve(library, imports, biome, key)
        except KeyError:
            asset, used_biome, used_class = resolve(library, imports, biome, 'soil' if cls == 'special' else cls)
        overlay = (library.get('overlays', {}).get('volcanic', {}).get(cls) or []) if spec.get('volcanic') else []
        overlay = [a for a in overlay if a in imports]
        if overlay:  # regional geology overlay (basaltic soils/rock), not a climate biome
            asset, used_biome, used_class = overlay[0], 'volcanic_overlay', cls
        meta = library['assets'][asset]; mean = meta['mean_linear_rgb']
        target = float(meta.get('target_albedo') if overlay else (entry.get('target_albedo') or meta.get('target_albedo') or DEFAULT_TARGET[cls]))
        scale = min(8. if overlay else 2.5, max(.4, target / max(luminance(mean), 1e-3)))
        hue_gain = imagery_hue_gain(entry, mean, cls)
        entry.update(name=cls, asset=asset, resolved_biome=used_biome, resolved_class=used_class,
                     color_texture=imports[asset]['color'], normal_texture=imports[asset]['normal'], roughness_texture=imports[asset]['roughness'],
                     tile_m=float(meta.get('tile_m') or 2.), mean_linear_rgb=mean, target_albedo=target,
                     albedo_scale=[scale * g for g in (hue_gain or meta.get('neutralise_rgb_gain') or
                                   ([luminance(mean) / max(m, 1e-3) for m in mean] if (biome, cls) in NEUTRALISE_BIOME and not overlay else [1., 1., 1.]))])
        if hue_gain:
            entry['hue_from_imagery'] = {'rgb_gain': [round(g, 4) for g in hue_gain], 'strength': HUE_FROM_IMAGERY}
        resolved.append(entry)
    spec['tint_near_m'] = 250.; spec['tint_far_m'] = 1500.  # keep class texture detail well into the far field
    spec['classes'] = resolved
    return [(e['name'], e['asset'], e['resolved_biome']) for e in resolved]


if __name__ == '__main__':
    library = json.loads((ROOT / 'data/assets/surfaces_v3/library_v3.json').read_text(encoding='utf-8'))
    imports = json.loads((ROOT / 'data/assets/surfaces_v3/ground_class_v3_imports.json').read_text(encoding='utf-8'))['imported']
    for path in sys.argv[1:]:
        print(path, bind(path, library, imports))
