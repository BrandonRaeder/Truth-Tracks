"""MIT. Deadwood v2: fallen logs, stumps and fallen branches on woodland with a density that follows forest type, climate
and canopy (appearance priors, never surveyed deadwood). Writes scene key `deadwood` schema 2 (TruthDeadwood.cpp reads
data/assets/deadwood_catalog_v2.json for it; schema-1 layers keep the v1 catalog).

Density (pieces per hectare under full canopy, before slope / support / clearance rejections), from the
surface_classes_v3 biome and the forest floor v1 humidity proxy (moss potential):

  biome group          logs   stumps  branches   (coarse woody debris literature ranges: humid old-growth temperate
  temperate humid      110    10      260         and boreal stands carry the most fallen logs; tropical floors turn
  temperate / mixed     50    14      190         over fast (fewer large logs, many branches); dry woodland little)
  boreal                45    12      160
  tropical              28     5      210
  dry (med./savanna)    12     6       80

x local crown cover (forest_floor_v1 B; gaps and edges carry less) x (0.7 + 0.6 humidity). Placement: deterministic
4 m UTM lattice (hash per cell), kind drawn by the relative densities; logs / branches lie along the slope-fitted
ground with distributed longitudinal contact (v1 fit), stumps stand upright with their root flare on the ground.
Rejections: non-woodland (WorldCover 10 + ground mask), rock / snow, mapped exclusions (roads, buildings, water),
trail treads (trails_barriers_v1 clearance), standing trunks of every rendered tree (canopy_trees_v1 + lattice), slope.

Usage: .venv/Scripts/python.exe tools/prepare_deadwood_v2.py data/scenes/<scene>.json [--limit 30000]
"""
import argparse
import copy
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from prepare_scene import local_point  # noqa: E402
from prepare_surface_mask import ground_exclusions  # noqa: E402
from prepare_understory import sample  # noqa: E402
from grade_roads import render_terrain  # noqa: E402
from rendered_terrain_height import RenderedHeight  # noqa: E402
from prepare_deadwood import terrain_digest, rotation, fit_height  # noqa: E402
import prepare_forest_floor_v1 as FF  # noqa: E402
import scene_io_v1  # noqa: E402

CATALOG = ROOT / 'data/assets/deadwood_catalog_v2.json'
SPACING = 4.0
DENSITY = {  # pieces / ha under full canopy: logs, stumps, branches
    'temperate_humid': (110., 10., 260.), 'temperate': (50., 14., 190.), 'boreal': (45., 12., 160.),
    'tropical': (28., 5., 210.), 'dry': (12., 6., 80.)}
SCALE = {'log': (.8, 1.7), 'stump': (.6, 1.25), 'branch': (.7, 1.5)}
DECAY = {'temperate_humid': (.15, .3, .35, .2), 'temperate': (.25, .35, .3, .1), 'boreal': (.3, .35, .25, .1),
         'tropical': (.1, .3, .35, .25), 'dry': (.45, .35, .15, .05)}   # stage shares 0..3 (bark / sloughing / mossy / collapsed)
MOSS_ON_WOOD = {'temperate_humid': 1., 'temperate': .7, 'boreal': .8, 'tropical': .5, 'dry': .15}


def group(biome, humid):
    if biome.startswith('tropical_rain') or biome == 'wetland' and humid > .5:
        return 'tropical' if biome.startswith('tropical') else 'temperate_humid'
    if biome in ('tropical_savanna', 'mediterranean', 'arid_desert'):
        return 'dry'
    if biome in ('boreal', 'arctic_tundra', 'alpine'):
        return 'boreal'
    return 'temperate_humid' if humid > .55 else 'temperate'


def prepare(scene_path, limit=36000):
    scene_path = Path(scene_path)
    original = json.loads(scene_path.read_text(encoding='utf-8'))
    scene = copy.deepcopy(original)
    ground = scene['ground_materials']; cover = scene['landcover_raster']; ffv = scene.get('forest_floor_v1')
    if not ffv:
        raise ValueError('run tools/prepare_forest_floor_v1.py first (canopy cover / humidity)')
    biome = ground['surface_classes_v3'].get('biome', 'temperate')

    def pixels(file, sha):
        p = ROOT / file; assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, file
        return np.asarray(Image.open(p))
    base = pixels(ground['mask_file'], ground['mask_sha256']); classes = pixels(cover['file'], cover['source']['sha256'])
    natural = ground.get('natural_surfaces'); nmask = pixels(natural['mask_file'], natural['sha256']) if natural else np.zeros_like(base)
    ffmask = pixels(ffv['mask']['file'], ffv['mask']['sha256']).astype(np.float32) / 255.
    catalog = json.loads(CATALOG.read_bytes())
    kinds = [c['kind'] for c in catalog]
    verts = []
    for asset in catalog:
        p = ROOT / asset['positions_file']; assert hashlib.sha256(p.read_bytes()).hexdigest() == asset['positions_sha256']
        v = np.unique(np.fromfile(p, dtype='<f4').reshape(-1, 3), axis=0).astype(float) * .01
        if len(v) > 4000:
            v = v[np.random.default_rng(7).choice(len(v), 4000, replace=False)]   # deterministic subset for fitting
        if asset['kind'] != 'stump':
            assert np.argmax(np.ptp(v, axis=0)) == 0
        verts.append(v)
    by_kind = {k: [i for i, kk in enumerate(kinds) if kk == k] for k in ('log', 'stump', 'branch')}
    surface = render_terrain(scene); surface['heights_m'] = np.asarray(surface['heights_m'])
    terrains = [RenderedHeight(surface, native) for native in (False, True)]
    terrain = scene['terrain']; bounds = shapely.box(terrain['west_m'], terrain['south_m'], terrain['east_m'], terrain['north_m'])
    blocked = shapely.union_all(ground_exclusions(scene)); shapely.prepare(blocked)
    ext = ground['surface_classes_v3']['extent_m']
    tr = FF.trees(scene, ext); tkd = cKDTree(tr[:, :2]) if len(tr) else None
    treads = [np.asarray(c['p'], float).reshape(-1, 2) for c in (scene.get('trails_barriers_v1') or {}).get('clearance', [])]
    treads = np.vstack(treads) if treads else np.zeros((0, 2)); trkd = cKDTree(treads) if len(treads) else None
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']; zone = min(60, math.floor((lon + 180) / 6) + 1)
    epsg = (32600 if lat >= 0 else 32700) + zone
    project = Transformer.from_crs(4326, epsg, always_xy=True); geo = Transformer.from_crs(epsg, 4326, always_xy=True); cx, cy = project.transform(lon, lat)
    radius = max(abs(terrain[k]) for k in ('west_m', 'east_m', 'south_m', 'north_m'))
    gxs = np.arange(math.floor((cx - radius) / SPACING), math.ceil((cx + radius) / SPACING))
    gys = np.arange(math.floor((cy - radius) / SPACING), math.ceil((cy + radius) / SPACING))
    # cell centres -> local metres (vectorised; the per-cell hash below adds the jitter)
    GX, GY = np.meshgrid(gxs, gys, indexing='ij'); lo_, la_ = geo.transform((GX.ravel() + .5) * SPACING, (GY.ravel() + .5) * SPACING)
    phi = math.radians(lat); a_, e2 = 6378137.0, 6.69437999014e-3   # prepare_scene.local_point, vectorised
    nrad = a_ / math.sqrt(1 - e2 * math.sin(phi) ** 2); mrad = a_ * (1 - e2) / (1 - e2 * math.sin(phi) ** 2) ** 1.5
    e0 = np.radians(np.asarray(lo_) - lon) * nrad * math.cos(phi); n0 = np.radians(np.asarray(la_) - lat) * mrad
    inside = (e0 > terrain['west_m'] + 3) & (e0 < terrain['east_m'] - 3) & (n0 > terrain['south_m'] + 3) & (n0 < terrain['north_m'] - 3)
    wood = sample(classes, cover, np.c_[e0, n0]) == 10
    keep = inside & wood
    FF_sample = lambda pts: sample(ffmask, ext, pts)
    grp_of = lambda hum: group(biome, hum)
    # habitat humidity (ground_materials.forest_floor A: precipitation x climate x canopy height), not the moss potential
    ffl = ground['forest_floor']; hmask = pixels(ffl['file'], ffl['sha256']).astype(np.float32) / 255.
    H_sample = lambda pts: sample(hmask, ffl['extent_m'], pts)[:, 3]
    fv = FF_sample(np.c_[e0, n0]); hv = H_sample(np.c_[e0, n0])
    candidates = []; rejections = Counter(); stats = Counter()
    for k in np.nonzero(keep)[0]:
        gx, gy = int(GX.ravel()[k]), int(GY.ravel()[k])
        identity = hashlib.sha256(f'deadwood2:{epsg}:{gx}:{gy}:953'.encode()).hexdigest(); rng = random.Random(int(identity[:16], 16))
        cov, humid = float(fv[k, 2]), float(hv[k])
        dens = np.array(DENSITY[group(biome, humid)]) * cov * (.7 + .6 * humid)
        p = dens * SPACING * SPACING / 1e4
        u = rng.random()
        if u >= p.sum():
            continue
        kind = ('log', 'stump', 'branch')[int(np.searchsorted(np.cumsum(p), u, side='right'))]
        lo_k, la_k = geo.transform((gx + .5 + rng.uniform(-.45, .45)) * SPACING, (gy + .5 + rng.uniform(-.45, .45)) * SPACING)
        e, n, _ = local_point(la_k, lo_k, lat, lon)
        variant = rng.choice(by_kind[kind]); scale = rng.uniform(*SCALE[kind]); yaw = rng.uniform(0, 360)
        candidates.append((identity, float(e), float(n), variant, kind, scale, yaw))
    # budget: keep a deterministic hash-ordered subset (uniform thinning, no spatial bias)
    candidates.sort()   # hash order: stopping at the budget thins uniformly (no spatial bias)
    budget = {'log': int(limit * .3), 'stump': int(limit * .1), 'branch': int(limit * .6)}
    items = []
    for identity, e, n, variant, kind, scale, yaw0 in candidates:
        if stats[kind] >= budget[kind]:
            rejections['instance_budget'] += 1; continue
        source = verts[variant]; d = np.ptp(source, axis=0) * scale
        xy = np.array([[e - 2, n], [e + 2, n], [e, n - 2], [e, n + 2]])
        heights = terrains[0].height(xy); a = (heights[1] - heights[0]) / 4; b = (heights[3] - heights[2]) / 4
        if np.hypot(a, b) > math.tan(math.radians(32 if kind == "stump" else 36)):
            rejections['slope'] += 1; continue
        near = tkd.query_ball_point([e, n], float(np.hypot(*d[:2])) / 2 + 1.5) if tkd is not None else []
        clear = [min(1., .3 + .02 * tr[i, 2]) for i in near]
        for yaw in ([yaw0] if kind == 'stump' else [yaw0, yaw0 + 45, yaw0 + 90, yaw0 + 135]):   # fallen pieces lie between stems
            matrix = rotation(0., 0., yaw) if kind == 'stump' else rotation(a, b, yaw)
            rotated = (source * scale) @ matrix.T; rotated[:, 1] *= -1; rotated[:, :2] += [e, n]
            hull = shapely.MultiPoint(rotated[::max(1, len(rotated) // 300), :2]).convex_hull.buffer(.1)
            if not any(hull.distance(shapely.Point(tr[i, :2])) < c for i, c in zip(near, clear)):
                break
        else:
            rejections['standing_trunk'] += 1; continue
        lo = rotated[:, :2].min(axis=0); hi = rotated[:, :2].max(axis=0); envelope = shapely.box(*(lo - .1), *(hi + .1))
        if not bounds.covers(envelope) or blocked.intersects(hull):
            rejections['mapped_exclusion'] += 1; continue
        if trkd is not None and trkd.query([e, n])[0] < .6 * np.hypot(*d[:2]) + 1.5:
            rejections['trail'] += 1; continue
        xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 8), np.linspace(lo[1], hi[1], 5)); probes = np.column_stack((xx.ravel(), yy.ravel()))
        bs = sample(base, ground['extent_m'], probes); ns = sample(nmask, ground['extent_m'], probes)
        if (sample(classes, cover, probes) != 10).any() or (bs[:, 1] < 230).any() or (ns[:, :2].astype(int).sum(axis=1) > 25).any():
            rejections['nonwoodland_or_unsupported'] += 1; continue
        if kind == 'stump':
            basev = rotated[rotated[:, 2] < .08 * d[2] + .02]
            fits = []
            for t in terrains:
                g = t.height(basev[:, :2]); up = float(np.median(g - basev[:, 2])) - .03
                gaps = basev[:, 2] + up - g
                fits.append(None if gaps.max() > .25 or gaps.min() < -.3 else (up, [float(gaps.min()), float(gaps.max())], 1.))
        else:
            fits = [fit_height(rotated, source[:, 0] * scale, t, d[2]) for t in terrains]
        if any(f is None for f in fits):
            rejections['insufficient_support'] += 1; continue
        stats[kind] += 1
        # decay stage (0 sound bark, 1 bark sloughing, 2 mossy / softened, 3 collapsed) and moss cover, by climate group
        drng = random.Random(int(identity[16:32], 16)); hum = float(H_sample(np.array([[e, n]]))[0])
        stage = int(np.searchsorted(np.cumsum(DECAY[grp_of(hum)]), drng.random(), side='right')); stage = min(stage, 3)
        moss = float(np.clip(MOSS_ON_WOOD.get(grp_of(hum), 1.) * min(1., hum * 1.6) * (.25 + .25 * stage) * (.6 if kind == 'branch' else 1.) * (.7 + .6 * drng.random()), 0, 1))
        decay_rec = {'decay': stage, 'moss': round(moss, 3)}
        if stage == 3 and kind == 'log':
            decay_rec['scale_z'] = round(.68 + .1 * drng.random(), 3)   # collapsed, half-buried trunk
        items.append({**decay_rec, 'id': 'deadwood_' + identity[:16], 'variant': variant, 'kind': kind, 'position_enu_m': [e, n, fits[0][0]], 'native_up_m': fits[1][0],
                      'quaternion_ue': Rotation.from_matrix(matrix).as_quat().tolist(), 'scale': scale,
                      'footprint_enu_m': list(map(list, hull.simplify(.05).exterior.coords)),
                      'vertex_gap_range_m': {'runtime': fits[0][1], 'native': fits[1][1]}, 'contact_span_fraction': [f[2] for f in fits]})
    area_ha = float(keep.sum()) * SPACING * SPACING / 1e4
    layer = {'schema_version': 2, 'instances': items, 'asset_catalog': CATALOG.relative_to(ROOT).as_posix(),
             'asset_catalog_sha256': hashlib.sha256(CATALOG.read_bytes()).hexdigest(), 'terrain_sha256': terrain_digest(surface),
             'ground_sha256': ground['mask_sha256'], 'natural_sha256': natural['sha256'] if natural else None,
             'source_landcover_sha256': cover['source']['sha256'], 'source_forest_floor_v1_sha256': ffv['mask']['sha256'],
             'spacing_m': SPACING, 'density_group': group(biome, float(np.median(hv[keep])) if keep.any() else 0.),
             'density_per_ha_full_canopy': {k: list(v) for k, v in DENSITY.items()}, 'maximum_instances': limit,
             'counts': dict(stats), 'woodland_ha': round(area_ha, 1),
             'pieces_per_woodland_ha': {k: round(v / max(area_ha, 1e-6), 1) for k, v in stats.items()},
             'rejections': dict(rejections), 'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'scope': 'CC0 log, stump and fallen-branch scans; inferred locations within mapped woodland, density by biome / humidity / canopy cover; decay stage (0-3) and moss cover per piece by climate group / humidity (moss + decay drawn by the deadwood material, collapsed logs flattened via scale_z).',
             'limitations': ['Not a deadwood inventory, mortality or stand-age model; no decay classes beyond the scans; no collision or physics.',
                             'Vertex penetration and distributed contact checked (logs, branches); stumps sit on their root flare.']}
    if items:  # inspection view (as v1): nearest piece to the origin with a clear camera 5 m away
        for item in sorted(items, key=lambda i: i['position_enu_m'][0] ** 2 + i['position_enu_m'][1] ** 2):
            e, n, z = item['position_enu_m']
            for angle in np.arange(8) * math.pi / 4:
                camera = np.array([e + 5 * math.cos(angle), n + 5 * math.sin(angle)])
                if not bounds.contains(shapely.Point(camera)) or blocked.covers(shapely.Point(camera)):
                    continue
                if tkd is not None and tkd.query(camera)[0] < 1.5:
                    continue
                layer['inspection'] = {'camera_enu_m': [*camera, float(terrains[0].height(camera[None, :])[0]) + 1.7],
                                       'look_at_enu_m': [e, n, z + .3]}
                break
            if 'inspection' in layer:
                break
    scene_io_v1.update_scene_keys(scene_path, {'deadwood': layer}, expect={'terrain': original['terrain']})
    return layer


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('scenes', nargs='+'); ap.add_argument('--limit', type=int, default=36000); a = ap.parse_args()
    for s in a.scenes:
        L = prepare(s, a.limit)
        print(Path(s).stem, json.dumps({k: L[k] for k in ('density_group', 'counts', 'pieces_per_woodland_ha', 'rejections', 'woodland_ha')}), flush=True)
