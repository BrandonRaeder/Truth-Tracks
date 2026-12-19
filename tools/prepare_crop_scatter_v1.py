"""MIT. Precompute row-aligned crop/field scatter instances (scene key crop_scatter_v1).

Uses the surface_classes_v3 rasters of a derived scene: weights3 (crop_green, crop_bare, pasture, special)
and aux (R row angle 0..180 deg, G field id, B crop state, A row strength). Crop type comes from the
key's land-use info when present (e.g. USDA CDL corn/soy), else from biome. Paddy (special use) gets rice,
vineyard gets vine-row modules, bare fields/pasture get sparse hay bales. Appearance only.
Usage: prepare_crop_scatter_v1.py data/scenes/<name>_classes_v3.json [...]
"""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
IMPORTS = ROOT / 'data/assets/vegetation_procedural_v1/ue_imports_v1.json'
OUT = ROOT / 'data/scatter/crop_scatter_v1'
RADIUS_M = 250.          # pre-v1 crop radius (static registration); TT_CROP_RADIUS_M restores this circle (diagnostics)
CROP_HALF = None         # grass extension v1: crops cover the class-raster core rectangle (set per scene in prepare())
MAX_PER_GROUP = 4_000_000  # per mesh variant (pre-v1 350k inside 250 m); registration is camera-streamed (TruthCropScatter.cpp)


def crop_inside(x, y):
    if CROP_HALF is None:
        return np.hypot(x, y) < RADIUS_M
    return (np.abs(x) < CROP_HALF[0]) & (np.abs(y) < CROP_HALF[1])


IMPORTS_GRASS = ROOT / 'data/assets/vegetation_procedural_v1/ue_imports_grass_v1.json'


# Opaque geometric vegetation v2 (tools/run_veg_opaque_v2.py + import_veg_opaque_v2.py): Nanite Foliage (Voxelize) meshes
# without alpha; used for every species it provides unless TT_VEG_V1=1.
IMPORTS_V2 = ROOT / 'data/assets/vegetation_opaque_v2/ue_imports_v2.json'
V2 = json.loads(IMPORTS_V2.read_text()) if IMPORTS_V2.exists() and os.environ.get('TT_VEG_V1') != '1' else None
V2_CAT = json.loads((ROOT / 'data/assets/vegetation_opaque_v2/catalog_v2.json').read_text()) if V2 else None
# Per-instance colour target: imagery colour / (blade top-view albedo x canopy_factor ** V2_CF_EXP). canopy_factor (per
# grass type, from the geometry: closed-stand nadir brightness relative to bare ground in Cycles) captures self-shadowing;
# Unreal (VSM + Lumen, blended blade normals) darkens less than the path tracer, so one exponent maps it, calibrated with
# tools/ff_consistency.py on demo_konza (oblique70/nadir120 vs nadir1500 ground luma) and checked on Banaue/Iowa.
V2_CF_EXP = 0.09
# veg3: per-type physical stand model (tools/grass_stand_v3.py; catalog stand_albedo measured in Cycles per grass type with
# its own geometry, palettes and the blade master's normal blend): instance colour c solves A c + V T + B c T + C c^2 = T for
# the local ground tint T, so the clump aggregate equals the ground colour from altitude. No tuned exponent; the old
# blade-mean / canopy_factor ** V2_CF_EXP path is kept only for types without stand_albedo (or TT_GRASS_CAL_V2=1).
# Stand parameters per type: measured in UE at nadir 120 m (tools/grass_ue_calibration_v3.py -> stand_ue_v3.json; the
# renderer cannot resolve blade-scale shadowing at altitude, so its aggregate is what must match the imagery), else the
# Cycles physical stand model (catalog stand_albedo).
_STAND_UE = ROOT / 'data/assets/vegetation_opaque_v2/stand_ue_v3.json'
V2_STAND = {**((V2_CAT or {}).get('stand_albedo') or {}), **(json.loads(_STAND_UE.read_text())['types'] if _STAND_UE.exists() else {})}     if V2 and os.environ.get('TT_GRASS_CAL_V2') != '1' else {}
V2_TIERS = 16             # opaque clumps cannot fade per pixel: exact per-tier Nanite instance cull at the tier midpoint
V2_FADE_SPACINGS = 700.   # geometry fade d0 = 700 lattice spacings: constant visible-instance budget across grass types
V2_RADIUS_M = 320.        # minimum scatter radius (as v1). Static registration capped this at 320 m: 480 m (2M clumps all
                          # registered) overflowed the Nanite node buffer (2.17M / 2.10M) at 1.5 km nadir.
# Grass extension v1: TruthCropScatter.cpp streams 64 m tiles per (mesh, fade tier) around the render camera (a tile-tier is
# registered only while the camera is within its cull distance + margin, 3D), so the registered set is bounded by the
# camera's visible set, not by the scene. The opaque v2 grass therefore covers the whole class-raster core rectangle
# (half-extents min(-W, E) x min(-S, N), feathered 40 m inwards; the ground shader's impostor gate uses the same rectangle
# through MPC_VegCanopy VegB). TT_GRASS_RADIUS_M forces the old circle of that radius (diagnostics).
V2_CORE_RADIUS = os.environ.get('TT_GRASS_RADIUS_M')


def v2_footprint(ext):
    """(lattice radius, half_extent or None): rectangle core footprint, or the TT_GRASS_RADIUS_M circle."""
    if V2_CORE_RADIUS:
        return float(V2_CORE_RADIUS), None
    hx, hy = min(-ext['west_m'], ext['east_m']), min(-ext['south_m'], ext['north_m'])
    return math.hypot(hx, hy) + 1., (hx, hy)


def meshes(species):
    if V2:
        v2 = sorted(a['mesh'] for a in V2['assets'].values() if a['species'] == species)
        if v2:
            return v2
    assets = dict(json.loads(IMPORTS.read_text())['assets'])
    if IMPORTS_GRASS.exists():
        assets.update(json.loads(IMPORTS_GRASS.read_text())['assets'])
    return sorted(a['mesh'] for a in assets.values() if a['species'] == species)


def is_v2(mesh_list):
    return bool(mesh_list) and all('/OpaqueV2/' in m for m in mesh_list)


def raster(spec):
    return np.asarray(Image.open(ROOT / spec['file']).convert('RGBA'), dtype=np.float32) / 255


def crop_species(key, biome, scene=None):
    text = json.dumps(key.get('landuse') or {}).lower()
    if 'corn' in text or 'maize' in text:
        return 'corn'
    if 'wheat' in text or 'barley' in text or 'grain' in text:
        return 'wheat'
    if 'rice' in text or 'paddy' in text:
        return 'rice'
    import regional_crops_v1  # region / Koppen / country prior (rice in monsoon Asia, highland cereals, maize belts)
    regional = regional_crops_v1.crop_prior(scene, key, biome)[0]
    if regional:
        return regional
    return {'temperate': 'corn', 'mediterranean': 'wheat', 'arid_desert': 'wheat', 'boreal': 'wheat', 'tropical_savanna': 'corn',
            'tropical_rainforest': 'rice', 'wetland': 'rice'}.get(biome, 'wheat')


def lattice(mask, angle_deg, extent, row_m, step_m, rng, field_ids=None):
    """Row-aligned points where mask>0.5, inside the crop footprint (crop_inside). Returns (x, y, yaw)."""
    h, w = mask.shape; W, E, S, N = extent['west_m'], extent['east_m'], extent['south_m'], extent['north_m']
    px = (E - W) / w; py = (N - S) / h
    xs, ys, yaws = [], [], []
    ids = np.unique(field_ids[mask > .5]) if field_ids is not None else [None]
    for fid in ids:
        sel = (mask > .5) & ((field_ids == fid) if fid is not None else True)
        rows, cols = np.nonzero(sel)
        if len(rows) == 0:
            continue
        a = math.radians(float(np.median(angle_deg[sel])) if angle_deg is not None else 0.)
        u = np.array([math.cos(a), math.sin(a)]); v = np.array([-u[1], u[0]])  # along row, across rows
        ex = W + (cols + .5) * px; ny = N - (rows + .5) * py
        keep = np.ones(ex.shape, bool) if CROP_HALF is not None else np.hypot(ex, ny) < RADIUS_M + 30  # raster cells are all inside the core
        if not keep.any():
            continue
        pts = np.stack([ex[keep], ny[keep]], 1); su = pts @ u; sv = pts @ v
        us = np.arange(su.min(), su.max(), step_m); vs = np.arange(sv.min(), sv.max(), row_m)
        if len(us) * len(vs) > 16_000_000:
            continue
        gu, gv = np.meshgrid(us, vs); gu = gu.ravel() + rng.uniform(-.08, .08, gu.size) * step_m; gv = gv.ravel() + rng.uniform(-.04, .04, gv.size) * row_m
        gx = gu * u[0] + gv * v[0]; gy = gu * u[1] + gv * v[1]
        ci = np.clip(((gx - W) / px).astype(int), 0, w - 1); ri = np.clip(((N - gy) / py).astype(int), 0, h - 1)
        ok = sel[ri, ci] & crop_inside(gx, gy)
        xs.append(gx[ok]); ys.append(gy[ok]); yaws.append(np.full(ok.sum(), math.degrees(a)))
    if not xs:
        return np.zeros((0,)), np.zeros((0,)), np.zeros((0,))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(yaws)


def store(out_dir, stem, data):
    """Write data as <stem>_<sha12>.bin, or reuse any existing <*>_<sha12>.bin with the same bytes. Returns (sha256, path)."""
    digest = hashlib.sha256(data).hexdigest(); out_dir.mkdir(parents=True, exist_ok=True)
    for other in out_dir.glob(f'*_{digest[:12]}.bin'):
        if other.stat().st_size == len(data) and hashlib.sha256(other.read_bytes()).hexdigest() == digest:
            return digest, other
    path = out_dir / f'{stem}_{digest[:12]}.bin'; path.write_bytes(data)
    return digest, path


def write_group(scene_name, species, mesh_list, x, y, yaw, scale_range, rng, cull_m, groups):
    if len(x) == 0 or not mesh_list:
        return
    if len(x) > MAX_PER_GROUP * len(mesh_list):
        keep = rng.choice(len(x), MAX_PER_GROUP * len(mesh_list), replace=False); x, y, yaw = x[keep], y[keep], yaw[keep]
    variant = rng.integers(0, len(mesh_list), len(x))
    for i, mesh in enumerate(mesh_list):
        m = variant == i
        if not m.any():
            continue
        data = np.stack([x[m], y[m], yaw[m] + rng.uniform(-12, 12, m.sum()), rng.uniform(*scale_range, m.sum())], 1).astype(np.float32).tobytes()
        digest, path = store(OUT, f'{scene_name}_{species}_{i}', data)
        groups.append(dict(species=species, mesh=mesh, file=path.relative_to(ROOT).as_posix(), sha256=digest, count=int(m.sum()), cull_m=cull_m))


import veg_canopy_v1 as vc  # noqa: E402  (shared lattice / LOD tiers / patch field with the ground shader)

GRASS_RADIUS_M = vc.GRASS_RADIUS_M
GRASS_BY_BIOME = {'temperate': 'temperate_meadow', 'boreal': 'temperate_meadow', 'tropical_rainforest': 'temperate_lawn',
                  'tropical_savanna': 'savanna_tussock', 'arid_desert': 'arid_sparse', 'mediterranean': 'savanna_tussock',
                  'alpine': 'alpine_tussock', 'arctic_tundra': 'tundra_sedge', 'wetland': 'wetland_sedge'}


def grass_type(scene, key, biome):
    fr = key.get('class_fractions') or {}
    grassy = sum(float(fr.get(c, 0)) for c in ('grass', 'dry_grass', 'pasture'))
    if biome == 'temperate' and grassy > .5 and len(scene.get('buildings') or []) < 20:
        return 'tallgrass_prairie'  # open temperate grassland (e.g. Konza)
    return GRASS_BY_BIOME.get(biome, 'temperate_meadow')


def bilinear(img, ext, east, north):
    """Sample an (h, w, c) raster covering extent ext (row 0 north) at ENU metres; pixel centres at +0.5."""
    from scipy.ndimage import map_coordinates
    h, w = img.shape[:2]
    cx = (east - ext['west_m']) / (ext['east_m'] - ext['west_m']) * w - .5
    cy = (ext['north_m'] - north) / (ext['north_m'] - ext['south_m']) * h - .5
    return np.stack([map_coordinates(img[..., k], [cy, cx], order=1, mode='nearest') for k in range(img.shape[2])], -1)


def imagery_ratio(scene):
    """Calibrated photo detail as the shader applies it from altitude: imagery / its own ~6 m mean (linear), and the GSD."""
    from scipy.ndimage import uniform_filter
    t = scene['terrain']; ext = t['imagery_extent_m']
    img = np.asarray(Image.open(ROOT / t['imagery_file']).convert('RGB'), dtype=np.float32) / 255
    img = img ** 2.2; h, w = img.shape[:2]
    gsd = (ext['east_m'] - ext['west_m']) / w
    size = max(1, int(round(6. / gsd)))
    mean = np.stack([uniform_filter(img[..., k], size, mode='nearest') for k in range(3)], -1)
    return np.clip(img / np.maximum(mean, .02), .25, 3.), ext, gsd


def grass_groups(scene, key, biome, name, ext, rng, groups):
    gtype = grass_type(scene, key, biome)
    mesh_list = meshes('grass_' + gtype)
    if not mesh_list:
        return None
    lod = dict(vc.GRASS_LOD[gtype])
    v2 = is_v2(mesh_list)
    if v2:
        lod['d0'] = V2_FADE_SPACINGS * lod['spacing']
    w0 = raster(key['weights'][0]); w3 = raster(key['weights'][3])
    weight = w0[..., 0] + w0[..., 1] + w3[..., 2]
    if gtype == 'wetland_sedge':  # sedges/rushes grow on wet mud too
        weight = weight + raster(key['weights'][2])[..., 3]
    weight = np.clip(weight, 0, 1)
    h, w = weight.shape; W, E, S, N = ext['west_m'], ext['east_m'], ext['south_m'], ext['north_m']
    radius, half = v2_footprint(ext) if v2 else (GRASS_RADIUS_M, None)
    cells = vc.lattice(radius, lod['spacing'])
    east, north = cells['x'], -cells['y']  # lattice is in UE world metres (y = -north)
    ci = np.clip(((east - W) / (E - W) * w).astype(int), 0, w - 1); ri = np.clip(((N - north) / (N - S) * h).astype(int), 0, h - 1)
    ok = cells['presence'] <= weight[ri, ci] ** vc.PRESENCE_EXP * vc.footprint_gate(cells['x'], cells['y'], half, radius)
    sel = {k: v[ok] for k, v in cells.items()}; east, north = east[ok], north[ok]
    # Instance colour (per-instance custom data, linear multiplier on the blade texture): local imagery colour, photo
    # detail and the shared patch field, so the clump field averages to what the ground shows from altitude.
    tint_img = np.asarray(Image.open(ROOT / key['tint']['file']).convert('RGB'), dtype=np.float32) / 255
    colour = bilinear(tint_img, ext, east, north) ** 2.2
    ratio, iext, gsd = imagery_ratio(scene)
    colour *= bilinear(ratio, iext, east, north) ** .85
    colour *= vc.patch_rgb(sel['x'], sel['y'], gsd) * sel['bright'][:, None] * vc.CLUMP_GAIN
    stand = V2_STAND.get('grass_' + gtype) if v2 else None
    if stand:
        import grass_stand_v3
        colour = grass_stand_v3.solve(colour, stand)
    else:
        blade_mean = (np.asarray(V2_CAT['blade_mean_top_lin']['grass_' + gtype]) * V2_CAT['canopy_factor'].get('grass_' + gtype, 1.) ** V2_CF_EXP
                      if v2 else vc.BLADE_MEAN[gtype])
        colour = np.clip(colour / np.asarray(blade_mean), .1, 10.)
    # Bound the per-channel correction relative to green: very large red/blue gains amplify the blade texture's own
    # chroma noise into pink/purple speckle (e.g. green meadow blades on a beige NAIP field).
    # (v3 stand model: bound 6 - per-blade palette entries carry little texel chroma noise, and a physically solved colour
    # often needs > 3x, e.g. green-palette meadow blades on a grey-brown field)
    k = 6. if stand else 3.
    g = colour[:, 1:2]; colour = np.concatenate([np.clip(colour[:, :1], g / k, g * k), g, np.clip(colour[:, 2:], g / k, g * k)], 1)
    # mesh variant / yaw from the lattice cell hash (not the scene rng): a clump looks the same whatever the scatter radius
    variant = np.minimum((vc.gc_hash(sel['i'], sel['j'], 5701) * len(mesh_list)).astype(int), len(mesh_list) - 1)
    yaw = 360. * vc.gc_hash(sel['i'], sel['j'], 5801)
    OUT.mkdir(parents=True, exist_ok=True)
    ntier = V2_TIERS if v2 else vc.TIERS
    tier = np.minimum((sel['fade_u'] * ntier).astype(int), ntier - 1)
    for mi, mesh in enumerate(mesh_list):
        for t in range(ntier):
            m = (variant == mi) & (tier == t)
            if not m.any():
                continue
            data = np.concatenate([np.stack([east[m], north[m], yaw[m], sel['scale'][m]], 1), colour[m], vc.fade_m(lod['d0'], sel['fade_u'][m])[:, None]], 1).astype(np.float32).tobytes()
            digest, path = store(OUT, f'{name}_grass_{gtype}_{mi}_t{t}', data)
            if v2:  # opaque: Nanite's per-instance end-cull (instance centre, exact) at the tier midpoint; the ground shader's
                cull = lod['d0'] * (vc.FADE_START + (1 - vc.FADE_START) * (t + .5) / ntier)  # per-clump impostor fade straddles it
            else:   # +25 m: Nanite's chunk test is conservative; the masked material does the exact per-clump fade
                cull = vc.tier_end_m(lod['d0'], t) + 25.
            groups.append(dict(species='grass_' + gtype, mesh=mesh, file=path.relative_to(ROOT).as_posix(), sha256=digest, count=int(m.sum()),
                               cull_m=round(cull, 2), stride=8, custom_data='rgb_tint,fade_m', opaque_v2=v2))
    lod['tiers'] = ntier; lod['v2'] = v2; lod['radius_m'] = min(half) if half else radius; lod['half_extent_m'] = [round(h, 3) for h in half] if half else None; lod['calibration'] = 'stand_model_v3' if stand else 'blade_mean_v2'
    return gtype, lod, gsd


def prepare(scene_path, write=True):
    scene_path = Path(scene_path); scene = json.loads(scene_path.read_text(encoding='utf-8'))
    inputs = {k: scene.get(k) for k in INPUT_KEYS}
    key = scene['ground_materials']['surface_classes_v3']; biome = key.get('biome', 'temperate')
    w3 = raster(key['weights'][3]); aux = raster(key['aux']); ext = key['extent_m']
    global CROP_HALF
    CROP_HALF = None if os.environ.get('TT_CROP_RADIUS_M') else (min(-ext['west_m'], ext['east_m']), min(-ext['south_m'], ext['north_m']))
    if aux.shape[:2] != w3.shape[:2]:
        aux = np.asarray(Image.open(ROOT / key['aux']['file']).convert('RGBA').resize(w3.shape[1::-1], Image.NEAREST), dtype=np.float32) / 255
    angle = aux[..., 0] * 180.; field = (aux[..., 1] * 255).astype(np.int32)
    rng = np.random.default_rng(int(hashlib.sha256(scene_path.name.encode()).hexdigest()[:8], 16))
    name = scene_path.stem; groups = []
    crop = crop_species(key, biome, scene)
    import regional_crops_v1
    rice_stage = regional_crops_v1.rice_state(scene, key)
    special = str(key.get('special_use') or '')
    spacing = {'corn': (.76, .55, (.9, 1.1)), 'wheat': (.35, .35, (.85, 1.15)), 'rice': (.45, .45, (.85, 1.1))}[crop]
    x, y, yaw = lattice(w3[..., 0], angle, ext, spacing[0], spacing[1], rng, field)
    write_group(name, crop, regional_crops_v1.state_meshes(meshes(crop), crop, rice_stage), x, y, yaw, spacing[2], rng, 350., groups)
    if special == 'paddy':
        x, y, yaw = lattice(w3[..., 3], angle, ext, .45, .45, rng, field)
        write_group(name, 'rice', regional_crops_v1.state_meshes(meshes('rice'), 'rice', rice_stage), x, y, yaw, (.85, 1.1), rng, 300., groups)
    if special == 'vineyard':
        x, y, yaw = lattice(w3[..., 3], angle, ext, 2.5, 6., rng, field)
        write_group(name, 'grapevine', meshes('grapevine') or meshes('grape'), x, y, yaw, (.95, 1.05), rng, 500., groups)
    bales = (w3[..., 1] + w3[..., 2]) > .6
    xs, ys, ya = lattice(bales.astype(np.float32), None, ext, 48., 48., rng)
    if len(xs):
        keep = rng.random(len(xs)) < .35
        write_group(name, 'hay', meshes('hay') or meshes('hay_bale'), xs[keep], ys[keep], rng.uniform(0, 360, keep.sum()), (.95, 1.05), rng, 800., groups)
    grass = grass_groups(scene, key, biome, name, ext, rng, groups)
    if grass:
        gtype, lod, gsd = grass
        # radius_m: inscribed circle (every consumer's 'inside the scatter' test stays conservative); half_extent_m: the
        # rectangle footprint (TruthCropScatter.cpp -> MPC_VegCanopy VegB) when present
        scene['grass_scatter_v2'] = dict(type=gtype, radius_m=lod['radius_m'], half_extent_m=lod['half_extent_m'], feather_m=vc.GRASS_FEATHER_M, spacing_m=lod['spacing'],
                                         clump_radius_m=lod['radius'], fade_d0_m=lod['d0'], fade_tiers=lod['tiers'], imagery_gsd_m=round(gsd, 3),
                                         geometry='opaque_v2 (Nanite Foliage, Voxelize)' if lod['v2'] else 'masked_cards_v1',
                                         colour_calibration=lod.get('calibration'),
                                         lod='veg_canopy_v1: shared lattice; per-tier Nanite end-cull thinning; ground-shader impostors beyond',
                                         streaming='camera_tiles_v1' if lod['v2'] else None,
                                         scope='Biome grass clumps replace legacy grass over the core (camera-streamed tiles).')
    else:
        scene.pop('grass_scatter_v2', None)
    scene['crop_scatter_v1'] = dict(version=1, groups=groups, radius_m=RADIUS_M if CROP_HALF is None else min(CROP_HALF),
                                    half_extent_m=None if CROP_HALF is None else [round(h, 3) for h in CROP_HALF], crop=crop, special_use=special or None,
                                    scope='Row-aligned appearance scatter inside crop classes over the core (camera-streamed tiles); not mapped plant counts.')
    if write:
        write_keys(scene_path, scene, inputs)
    return [(g['species'], g['count']) for g in groups]


INPUT_KEYS = ('ground_materials', 'terrain')   # what the scatter is derived from (class maps, imagery, heights extent)


def write_keys(scene_path, scene, inputs):
    """Only crop_scatter_v1 / grass_scatter_v2, re-read + input check + atomic replace (tools/scene_io_v1.py)."""
    import scene_io_v1
    values = {'crop_scatter_v1': scene['crop_scatter_v1']}
    if 'grass_scatter_v2' in scene:
        values['grass_scatter_v2'] = scene['grass_scatter_v2']
    scene_io_v1.update_scene_keys(scene_path, values, expect=inputs, remove=() if 'grass_scatter_v2' in scene else ('grass_scatter_v2',))


def derive(parent_path, scene_path):
    """A derived scene (<parent>_classes_v3_<suffix>, e.g. lanes_v1 / traffic_v3) on the same class maps inherits the
    parent's scatter keys; groups its generator moved under data/scatter/lanes_v1 (pavement-cleared) are re-cleared
    against the derived scene's own road surfaces (prepare_lanes_v1.clean_dependents rule). Returns None when the class
    maps differ (the caller prepares the scene itself)."""
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8')); parent = json.loads(Path(parent_path).read_text(encoding='utf-8'))
    if scene['ground_materials'].get('surface_classes_v3') != parent['ground_materials'].get('surface_classes_v3'):
        return None
    inputs = {k: scene.get(k) for k in INPUT_KEYS}
    old = (scene.get('crop_scatter_v1') or {}).get('groups', [])
    crop = json.loads(json.dumps(parent['crop_scatter_v1'])); scene['crop_scatter_v1'] = crop
    if 'grass_scatter_v2' in parent:
        scene['grass_scatter_v2'] = parent['grass_scatter_v2']
    else:
        scene.pop('grass_scatter_v2', None)
    cleared = 0
    if any('/lanes_v1/' in g['file'] for g in old) and (scene.get('road_surfaces') or {}).get('asphalt', {}).get('vertices'):
        import shapely
        polys = []
        for key in ('asphalt', 'sidewalk'):
            mesh = scene['road_surfaces'].get(key) or {}
            if mesh.get('vertices'):
                v = np.asarray(mesh['vertices']); f = np.asarray(mesh['triangles']).reshape(-1, 3)
                polys.append(shapely.union_all(shapely.polygons(v[f, :2])))
        paved = shapely.union_all(polys).buffer(0); shapely.prepare(paved)
        for g in crop['groups']:
            data = np.frombuffer((ROOT / g['file']).read_bytes(), dtype=np.float32).reshape(-1, int(g.get('stride', 4)))
            inside = shapely.contains_xy(paved, data[:, 0].astype(float), data[:, 1].astype(float))
            if inside.any():
                digest, path = store(ROOT / 'data/scatter/lanes_v1', f"{Path(scene_path).stem}_{Path(g['file']).stem.rsplit('_', 1)[0]}",
                                     data[~inside].astype(np.float32).tobytes())
                g['file'] = path.relative_to(ROOT).as_posix(); g['sha256'] = digest; g['count'] = int((~inside).sum()); cleared += int(inside.sum())
        crop['groups'] = [g for g in crop['groups'] if g['count'] > 0]
    write_keys(scene_path, scene, inputs)
    return cleared


def prepare_all(directory=ROOT / 'data/scenes'):
    """Every scene with crop_scatter_v1: base *_classes_v3 scenes first, then derived <parent>_classes_v3_<suffix> scenes
    (inherit the parent's keys on identical class maps, else prepared themselves)."""
    paths = sorted(Path(directory).glob('*_classes_v3*.json'))
    def has_scatter(q):
        try:
            return b'"crop_scatter_v1"' in q.read_bytes()
        except OSError:
            return False
    paths = [q for q in paths if has_scatter(q)]
    bases = [q for q in paths if q.stem.endswith('_classes_v3')]; derived = [q for q in paths if q not in bases]
    report = {}
    for q in bases:
        try:
            counts = prepare(q); report[q.name] = dict(kind='base', instances=sum(c for _, c in counts))
        except Exception as e:  # noqa: BLE001  (report and continue: one broken scene must not stop the rollout)
            report[q.name] = dict(kind='base', error=repr(e))
        print(q.name, report[q.name], flush=True)
    for q in derived:
        parent = q.with_name(q.stem.split('_classes_v3')[0] + '_classes_v3.json')
        try:
            cleared = derive(parent, q) if parent.exists() and parent.name in report and 'error' not in report[parent.name] else None
            if cleared is None:
                counts = prepare(q); report[q.name] = dict(kind='derived_self', instances=sum(c for _, c in counts))
            else:
                report[q.name] = dict(kind='derived_inherited', parent=parent.name, cleared_under_pavement=cleared)
        except Exception as e:  # noqa: BLE001
            report[q.name] = dict(kind='derived', error=repr(e))
        print(q.name, report[q.name], flush=True)
    return report


if __name__ == '__main__':
    if sys.argv[1:2] == ['--all']:
        out = prepare_all(sys.argv[2] if len(sys.argv) > 2 else ROOT / 'data/scenes')
        rp = ROOT / 'reports/grass_extension_v1/rollout.json'; rp.parent.mkdir(parents=True, exist_ok=True); rp.write_text(json.dumps(out, indent=1))
    else:
        for p in sys.argv[1:]:
            print(p, prepare(p))
