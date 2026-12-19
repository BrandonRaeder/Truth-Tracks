"""MIT. Understory v2: camera-streamed forest understory (TruthUnderstoryV2.cpp) — sword-fern-scale ferns, shrubs
(salal / huckleberry / blueberry proxies), conifer and broadleaf saplings, forbs — with density by biome, light (crown cover)
and moisture, plus nurse-log seedlings. Writes the top-level scene key `understory_v2` and one RGBA8 density raster over the
surface_classes_v3 extent (1 m): R ferns, G shrubs, B saplings, A forbs, each plants per m2 = 2.55 x (value / 255)^2.

Per pixel (appearance priors from literature ranges, not a vegetation survey):
  fern    = F  x smoothstep(m0, m1, M) x (.55 + .45 L)                   sword fern cover 30-70 % in humid temperate stands
            (m0, m1) by group: humid temperate .30-.75, temperate .12-.55, boreal .20-.60, tropical .25-.70, dry .30-.80
  shrub   = S  x (.35 + .65 L) x (.5 + .5 M)
  sapling = Sa x (.15 + .85 L^1.5)                                         regeneration concentrates in gaps / edges
  forb    = Fo x (.15 + .85 L) x (1 - .6 needle) x (.4 + .6 M)             broadleaf floors, gaps
  x forest-floor class weight x 6-25 m patch noise (.3 .. 1.7); zero on root flares, trail treads, deadwood and boulders,
  slopes > 38 deg. M = habitat humidity (ground_materials.forest_floor A), L = 1 - .8 x crown cover (forest_floor_v1 B),
  needle = forest_floor_v1 R. (F, S, Sa, Fo) per biome group in BIOME below.
Ground layer (forest floor v3; second raster `ground`, R moss cushions, G lichen mats, same code):
  moss    = Dm x (moss potential / 0.6) x (.5 + .5 M)                       feather / cushion moss under shade, humid floors
  lichen  = Dl x L^1.5 x (1 - M)^1.2 x (.3 + .7 needle) x (1 - .7 moss)      reindeer-lichen mats on dry, open conifer floors
  x forest weight x 3-12 m clustering noise; moss potential = forest_floor_v1 G. (Dm, Dl) per group in GROUND below.
  Forms: moss_cushion_{a,b,c} / lichen_mat_{a,b,c} built from the Poly Haven moss_01 strands (CC0,
  tools/build_moss_cushions_v1_blender.py).
Runtime (TruthUnderstoryV2.cpp): 1 m cells around the camera, Poisson-like count per cell from the raster, deterministic
hash placement; full density to near_m, larger forms thinned with distance to far_m; Nanite HISM per mesh, instance cap.

Usage: .venv/Scripts/python.exe tools/prepare_understory_v2.py data/scenes/<scene>.json [...]
"""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import prepare_forest_floor_v1 as FF  # noqa: E402
import scene_io_v1  # noqa: E402

V = '/Game/Vegetation/Meshes/'; U2 = '/Game/Vegetation/UnderstoryV2/'; TS = '/Game/Vegetation/BiomeV1/tropical_shrub/'
m = lambda base, name: f'{base}{name}.{name}'
FERNS = [m(V, f'SM_fern_02_{c}') for c in 'abcd']
SHRUB_TALL = [m(V, f'SM_shrub_02_{c}') for c in 'abcd']; SHRUB_LOW = [m(V, f'SM_shrub_04_{c}') for c in 'abcd']
SAP_CONIFER = [m(U2, f'SM_understory_pine_sapling_small_{c}') for c in 'abc'] + [m(V, f'SM_FirYoung{c}') for c in 'ABC']
FORB = ([m(U2, f'SM_understory_celandine_01_{c}') for c in 'abcde'] + [m(U2, f'SM_understory_nettle_plant_{k}') for k in ('tall_a', 'tall_b', 'medium_a')]
        + [m(U2, f'SM_understory_shrub_01_{c}') for c in 'abch'] + [m(U2, f'SM_understory_shrub_03_{c}') for c in 'abcd'])
TROP = [m(TS, f'SM_sf_tropical_shrub_2f093afb_{k}') for k in (1, 2, 4)] + [m(TS, 'SM_sf_tropical_shrub_6afe1892')]
TROP_FERN = [m(TS, 'SM_sf_tropical_shrub_2f093afb_3')]
MOSS = [m(U2, f'SM_understory_moss_cushion_{c}') for c in 'abc']; LICHEN = [m(U2, f'SM_understory_lichen_mat_{c}') for c in 'abc']
# (moss cushions, lichen mats) per m2 at full suitability
GROUND = {'temperate_humid': (1.0, 0.), 'temperate': (.3, .15), 'boreal': (1.1, 1.6), 'tropical': (.15, 0.), 'dry': (.03, .05)}


def variants(meshes, h, w=1.):
    return [{'mesh': p, 'h_min': h[0], 'h_max': h[1], 'w': w} for p in meshes]


def forb_variants():
    out = []
    for p in FORB:
        h = (.1, .25) if 'celandine' in p else (.45, 1.0) if 'nettle' in p else (.25, .6)
        out.append({'mesh': p, 'h_min': h[0], 'h_max': h[1], 'w': .6 if 'nettle' in p else 1.})
    return out


# (fern, shrub, sapling, forb) plants / m2 at full suitability, and the form variants (target heights m)
BIOME = {
    'temperate_humid': dict(d=(1.6, .35, .06, .15), fern=variants(FERNS, (.6, 1.4)), shrub=variants(SHRUB_TALL, (.6, 1.6)) + variants(SHRUB_LOW, (.25, .5), .5)),
    'temperate': dict(d=(.25, .4, .1, 1.0), fern=variants(FERNS, (.35, .9)), shrub=variants(SHRUB_TALL, (.5, 1.4)) + variants(SHRUB_LOW, (.25, .45), .4)),
    'boreal': dict(d=(.08, 1.0, .07, .2), fern=variants(FERNS, (.3, .6)), shrub=variants(SHRUB_TALL, (.3, .75), 1.) + variants(SHRUB_LOW, (.25, .45), .4)),
    'tropical': dict(d=(.6, .6, .1, .2), fern=variants(FERNS, (.5, 1.2)) + variants(TROP_FERN, (.6, 1.4), 2.), shrub=variants(TROP, (.8, 2.4))),
    'dry': dict(d=(.02, .15, .03, .2), fern=variants(FERNS, (.25, .5)), shrub=variants(SHRUB_TALL, (.4, 1.1)) + variants(SHRUB_LOW, (.15, .35))),
}
SAPLINGS = dict(conifer=variants(SAP_CONIFER, (.5, 2.8)), broadleaf=variants(SHRUB_TALL, (1.4, 2.6)))
NEAR_M, FAR_M, MAX_INSTANCES = 60., 130., 80000


def biome_group(biome, humid_median):
    if biome.startswith('tropical'):
        return 'tropical' if biome == 'tropical_rainforest' or humid_median > .5 else 'dry'
    if biome in ('mediterranean', 'arid_desert'):
        return 'dry'
    if biome in ('boreal', 'arctic_tundra', 'alpine'):
        return 'boreal'
    return 'temperate_humid' if humid_median > .55 else 'temperate'


def value_noise(x, y, scale, seed):
    gx, gy = x / scale, y / scale
    ix, iy = np.floor(gx), np.floor(gy); fx, fy = gx - ix, gy - iy
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy)
    def h(a, b):
        z = np.sin(a * 127.1 + b * 311.7 + seed * 17.13) * 43758.5453
        return z - np.floor(z)
    return (1 - fy) * ((1 - fx) * h(ix, iy) + fx * h(ix + 1, iy)) + fy * ((1 - fx) * h(ix, iy + 1) + fx * h(ix + 1, iy + 1))


def resample(img, shape):
    return np.asarray(Image.fromarray(img.astype(np.float32)).resize((shape[1], shape[0]), Image.BILINEAR), np.float32)


def checked(rel, sha):
    p = ROOT / rel; assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, rel
    return np.asarray(Image.open(p))


def prepare(scene_path):
    scene_path = Path(scene_path); scene = json.loads(scene_path.read_text(encoding='utf-8'))
    gm = scene['ground_materials']; sc = gm['surface_classes_v3']; ffv = scene['forest_floor_v1']; ext = ffv['extent_m']
    mask = checked(ffv['mask']['file'], ffv['mask']['sha256']).astype(np.float32) / 255.; h, w = mask.shape[:2]
    needle, cover, prox = mask[..., 0], mask[..., 2], mask[..., 3]
    ffl = gm['forest_floor']; humid = resample(checked(ffl['file'], ffl['sha256'])[..., 3] / 255., (h, w))
    W = [checked(s['file'], s['sha256']).astype(np.float32) / 255. for s in sc['weights']]
    tot = sum(x.sum(axis=2) for x in W); forest = resample(np.where(tot > 1e-4, W[0][..., 2] / np.maximum(tot, 1e-4), 0), (h, w))
    t = scene['terrain']; hz = np.asarray(t['heights_m'], np.float32).reshape(t['height'], t['width'])
    sy = (t['north_m'] - t['south_m']) / (t['height'] - 1); sx = (t['east_m'] - t['west_m']) / (t['width'] - 1)
    gy, gx = np.gradient(hz, sy, sx); slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope = resample(slope, (h, w))  # terrain and class extents coincide (core rectangle)
    x = ext['west_m'] + (np.arange(w) + .5) * (ext['east_m'] - ext['west_m']) / w
    y = ext['north_m'] - (np.arange(h) + .5) * (ext['north_m'] - ext['south_m']) / h
    X, Y = np.meshgrid(x, y)
    grp = biome_group(sc.get('biome', 'temperate'), float(np.median(humid[forest > .5])) if (forest > .5).any() else .3)
    F, S, Sa, Fo = BIOME[grp]['d']
    L = 1 - .8 * cover; M = humid
    ss = lambda a, b, v: np.clip((v - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((v - a) / (b - a), 0, 1))
    patch = .3 + 1.4 * (.6 * value_noise(X, Y, 25., 3) + .4 * value_noise(X, Y, 6.5, 7))
    base = forest * patch * (slope < 38) * (prox > .22)
    fern_m = {'temperate_humid': (.25, .65), 'temperate': (.12, .55), 'boreal': (.2, .6), 'tropical': (.25, .7), 'dry': (.3, .8)}[grp]
    dens = np.stack([F * ss(*fern_m, M) * (.55 + .45 * L), S * (.35 + .65 * L) * (.5 + .5 * M), Sa * (.15 + .85 * L ** 1.5),
                     Fo * (.15 + .85 * L) * (1 - .6 * needle) * (.4 + .6 * M)], -1) * base[..., None]
    # exclusions: trail treads, deadwood footprints, boulders
    tr = from_bounds(ext['west_m'], ext['south_m'], ext['east_m'], ext['north_m'], w, h)
    shapes = [shapely.Polygon(p['footprint_enu_m']) for p in (scene.get('deadwood') or {}).get('instances', [])]
    shapes += [shapely.Point(r['position_enu_m'][:2]).buffer(r['footprint_radius_m']) for r in (scene.get('rocks') or {}).get('instances', []) if r.get('variant', 0) == 0]
    for c in (scene.get('trails_barriers_v1') or {}).get('clearance', []):
        pts = np.asarray(c['p'], float).reshape(-1, 2)
        if len(pts) >= 2:
            shapes.append(shapely.LineString(pts).buffer(1.1))
    if shapes:
        blocked = rasterize([(s_, 1) for s_ in shapes if s_.is_valid and not s_.is_empty], out_shape=(h, w), transform=tr, fill=0, dtype='uint8') > 0
        dens[blocked] = 0
    rgba = np.rint(255 * np.sqrt(np.clip(dens / 2.55, 0, 1))).astype(np.uint8)   # sqrt code: keeps sparse saplings (>= 4e-5 / m2)
    target = ROOT / 'data/rasters' / ('understory_v2_' + hashlib.sha256(rgba.tobytes()).hexdigest()[:16] + '.png')
    Image.fromarray(rgba, 'RGBA').save(target)
    # ground layer: moss cushions and lichen mats (clustered, small: near the camera only at runtime)
    Dm, Dl = GROUND[grp]; moss_p = np.clip(mask[..., 1] / .6, 0, 1)
    clus = .2 + 1.6 * (.65 * value_noise(X, Y, 12., 11) + .35 * value_noise(X, Y, 3., 13))
    gb = forest * clus * (slope < 38) * (prox > .15)
    gd = np.stack([Dm * moss_p * (.5 + .5 * M), Dl * L ** 1.5 * (1 - M) ** 1.2 * (.3 + .7 * needle) * (1 - .7 * moss_p)], -1) * gb[..., None]
    if shapes:
        gd[blocked] = 0
    g8 = np.zeros((h, w, 4), np.uint8); g8[..., :2] = np.rint(255 * np.sqrt(np.clip(gd / 2.55, 0, 1))); g8[..., 3] = 255
    gtarget = ROOT / 'data/rasters' / ('understory_v2_ground_' + hashlib.sha256(g8.tobytes()).hexdigest()[:16] + '.png')
    Image.fromarray(g8, 'RGBA').save(gtarget)
    # nurse logs: seedlings rooted on the top of decayed, mossy large logs (humid temperate / tropical stands)
    nurse = []
    cat = json.loads((ROOT / 'data/assets/deadwood_catalog_v2.json').read_text())
    if grp in ('temperate_humid', 'tropical'):
        nurse_meshes = SAP_CONIFER[:3] + FERNS if grp == 'temperate_humid' else FERNS
        for it in (scene.get('deadwood') or {}).get('instances', []):
            if it.get('kind') != 'log' or it.get('decay', 0) < 2 or it.get('moss', 0) < .35:
                continue
            d = np.asarray(cat[it['variant']]['dimensions_m']) * it['scale']
            if d[2] < .45:   # thin logs do not nurse trees
                continue
            rng = random.Random(int(hashlib.sha256(it['id'].encode()).hexdigest()[:12], 16))
            R = Rotation.from_quat(it['quaternion_ue'])
            p0 = np.array([it['position_enu_m'][0] * 100, -it['position_enu_m'][1] * 100, it['position_enu_m'][2] * 100])
            for k in range(rng.randint(2, 6)):
                local = np.array([rng.uniform(-.38, .38) * d[0] * 100, rng.uniform(-.12, .12) * d[1] * 100, d[2] * 100 * it.get('scale_z', 1.) * .92])
                q = p0 + R.apply(local)
                mesh_i = rng.randrange(len(nurse_meshes))
                hh = rng.uniform(.25, .9) if 'sapling' in nurse_meshes[mesh_i] else rng.uniform(.25, .5)
                nurse.append([mesh_i, round(q[0] / 100, 3), round(-q[1] / 100, 3), round(q[2] / 100, 3), round(hh, 3), round(rng.uniform(0, 360), 1)])
    else:
        nurse_meshes = []
    lat = float(scene['origin']['latitude'])
    key = dict(schema_version=1, generator='tools/prepare_understory_v2.py', generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               density=dict(file=target.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(target.read_bytes()).hexdigest(), width=w, height=h, res_m=1.),
               extent_m=dict(ext), encoding='plants per m2 = 2.55 x (value / 255)^2; R ferns, G shrubs, B saplings, A forbs', group=grp,
               forms=dict(fern=BIOME[grp]['fern'], shrub=BIOME[grp]['shrub'], sapling_conifer=SAPLINGS['conifer'], sapling_broadleaf=SAPLINGS['broadleaf'], forb=forb_variants(),
                          moss=variants(MOSS, (.06, .13)), lichen=variants(LICHEN, (.035, .07))),
               ground=dict(file=gtarget.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(gtarget.read_bytes()).hexdigest(), width=w, height=h, res_m=1.,
                           encoding='plants per m2 = 2.55 x (value / 255)^2; R moss cushions, G lichen mats'),
               near_m=NEAR_M, far_m=FAR_M, max_instances=MAX_INSTANCES,
               season=dict(seasonal_forbs=not sc.get('biome', '').startswith('tropical'), peak_doy=196 if lat >= 0 else 15),
               nurse_meshes=nurse_meshes, nurse=nurse,
               source=dict(forest_floor_v1_sha256=ffv['mask']['sha256'], deadwood_instances=len((scene.get('deadwood') or {}).get('instances', []))),
               stats=dict(mean_per_m2=[round(float(v), 4) for v in (dens.reshape(-1, 4).mean(0))], ground_per_m2=[round(float(v), 4) for v in gd.reshape(-1, 2).mean(0)],
                          nurse_seedlings=len(nurse)),
               limitations='Appearance priors: density by biome group, light (crown cover), habitat humidity and patch noise; '
                           'CC0 / CC-BY plant forms are functional proxies (fern_02 as sword fern, shrub_02 as salal / huckleberry), not species.')
    scene_io_v1.update_scene_keys(scene_path, {'understory_v2': key}, expect={'forest_floor_v1': ffv})
    return key


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('scenes', nargs='+'); a = ap.parse_args()
    for s in a.scenes:
        k = prepare(s)
        print(Path(s).stem, json.dumps({'group': k['group'], 'stats': k['stats']}), flush=True)
