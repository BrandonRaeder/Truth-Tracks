"""MIT. Forest floor v1: per-scene inputs for the GroundClassV3 forest-floor layer (litter / moss / root-zone soil /
canopy sky occlusion), derived only from scene data (canopy trees, forest type, climate, precipitation habitat).

Writes the top-level scene key `forest_floor_v1` (read by TruthGroundClass.cpp) and one RGBA8 mask over the
surface_classes_v3 extent at ~1 m:

  R  needle-litter fraction: crown-area-weighted conifer share of the rendered canopy trees (canopy_trees_v1, blurred
     ~5 m: litter falls near its tree), blended with the woodland prior of ground_materials.forest_floor (G: CGLS forest
     type / OSM leaf_type / climate) where no crowns are near.
  G  moss potential: habitat humidity (ground_materials.forest_floor A: precipitation normals x climate x canopy height)
     x shade (local crown cover). The shader thresholds it against value noise, so moss forms patches.
  B  canopy cover: crown discs of the rendered trees, blurred ~4 m (what an upward hemisphere sees). Drives the material
     sky occlusion under the canopy and how much the aerial tint (canopy colour) is distrusted at eye level.
  A  root-zone proximity: distance to the nearest trunk relative to that tree's root-flare radius (0.25 + 0.03 x height),
     A = clamp(d / (4 x r_root)); A < 0.25 lies inside the root flare (bare soil / roots, litter-free).

Components (CC0 scans from data/assets/surfaces_v3/library_v3.json, chosen by biome; the scan supplies pattern,
relief and roughness only) and prior colours (linear albedo; literature-range forest floor reflectances, not measured
here) are written with the key. Season: broadleaf litter is fresh (lighter, warmer) right after the leaf fall and
darkens as it decays; the shader evaluates this from the render date (FFDayOfYear, set at runtime) with the leaf-fall
day / deciduous share stored here.

Usage: .venv/Scripts/python.exe tools/prepare_forest_floor_v1.py data/scenes/<scene>.json [...]
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import scene_io_v1  # noqa: E402

RES_M = 1.0
MOSS_CLIMATE = {'tropical_rainforest': .3, 'tropical_savanna': .15, 'mediterranean': .45, 'arid_desert': .1, 'wetland': 1.1}
CONIFER_TOKENS = ('fir', 'pine', 'spruce', 'larch', 'cedar', 'cypress', 'conifer', 'juniper', 'hemlock', 'sequoia', 'thuja')
# Components per biome: (broadleaf litter, needle litter, moss, root-zone soil). Scans only give detail.
COMPONENTS = {
    'default': ('dry_decay_leaves', 'forest_leaves_04', 'Moss001', 'forest_ground_04'),
    'tropical_rainforest': ('ScatteredLeaves009', 'forest_leaves_04', 'brown_mud_leaves_01', 'forest_ground_06'),
    'tropical_savanna': ('dry_decay_leaves', 'forest_leaves_04', 'brown_mud_leaves_01', 'forest_ground_06'),
    'wetland': ('dry_decay_leaves', 'forest_leaves_04', 'Moss001', 'forest_ground_06'),
}
TILE_M = {'dry_decay_leaves': 1.6, 'forest_leaves_04': 1.4, 'Moss001': 0.9, 'forest_ground_04': 2.4, 'ScatteredLeaves009': 1.7,
          'brown_mud_leaves_01': 1.6, 'forest_ground_06': 2.1}
# Prior colours (linear sRGB albedo). Aged litter is a dark, moderately saturated brown (VIS albedo ~0.06-0.10);
# fresh autumn broadleaf litter is lighter and warmer; feather moss under conifers is olive, humid moss deeper green.
PRIOR = {
    'broadleaf_aged': (0.135, 0.095, 0.064), 'broadleaf_fresh': (0.215, 0.130, 0.064), 'broadleaf_tropical': (0.130, 0.097, 0.062),
    'needle': (0.150, 0.106, 0.072), 'moss_cold': (0.105, 0.113, 0.050), 'moss_humid': (0.075, 0.100, 0.038),
    'soil': (0.082, 0.065, 0.050), 'soil_tropical': (0.098, 0.068, 0.048),
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _checked_png(rel, digest):
    p = (ROOT / rel).resolve()
    if _sha(p) != digest:
        raise ValueError(f'hash mismatch {rel}')
    return np.asarray(Image.open(p)).astype(np.float32) / 255.


def _resample(img, src_ext, dst_x, dst_y):
    """Bilinear sample a north-up raster over src_ext at metre coordinates (x east, y north)."""
    h, w = img.shape[:2]
    c = (dst_x - src_ext['west_m']) / (src_ext['east_m'] - src_ext['west_m']) * w - .5
    r = (src_ext['north_m'] - dst_y) / (src_ext['north_m'] - src_ext['south_m']) * h - .5
    rr, cc = np.meshgrid(r, c, indexing='ij')
    return ndimage.map_coordinates(img, [rr, cc], order=1, mode='nearest')


def trees(scene, ext, pad=30.):
    """All rendered canopy trees within the extent (+pad): x, y, height, crown diameter, conifer flag."""
    rows = []
    for g in (scene.get('canopy_trees_v1') or {}).get('groups', []):
        f = ROOT / g['file']
        blob = f.read_bytes()
        if hashlib.sha256(blob).hexdigest() != g['sha256']:
            raise ValueError(f'canopy group hash mismatch {g["file"]}')
        a = np.frombuffer(blob, '<f4').reshape(-1, g['stride'])
        con = float(any(t in g['key'].lower() for t in CONIFER_TOKENS))
        rows.append(np.c_[a[:, 0], a[:, 1], a[:, 4], a[:, 5], np.full(len(a), con)])
    for t in (scene.get('vegetation') or {}).get('instances', []):  # legacy lattice trees (rendered in the core too)
        x, y = t['position'][:2]; h = float(t.get('height_m') or 8.)
        rows.append(np.array([[x, y, h, max(2., .45 * h * float(t.get('width_scale') or 1.)), float(t.get('kind') == 'conifer')]]))
    if not rows:
        return np.zeros((0, 5))
    a = np.vstack(rows)
    keep = (a[:, 0] > ext['west_m'] - pad) & (a[:, 0] < ext['east_m'] + pad) & (a[:, 1] > ext['south_m'] - pad) & (a[:, 1] < ext['north_m'] + pad)
    return a[keep & np.isfinite(a[:, :4]).all(axis=1)]


def splat_discs(t, x0, y1, w, h, weight):
    """Soft crown discs (1 inside 0.8 r, linear to 0 at r) accumulated on the grid; returns the sum."""
    out = np.zeros((h, w), np.float32)
    for (x, y, _, d, _), wt in zip(t, weight):
        r = max(.5, .5 * d)
        c0, c1 = int((x - r - x0) / RES_M), int((x + r - x0) / RES_M) + 1
        r0, r1 = int((y1 - (y + r)) / RES_M), int((y1 - (y - r)) / RES_M) + 1
        c0, r0 = max(c0, 0), max(r0, 0); c1, r1 = min(c1, w), min(r1, h)
        if c0 >= c1 or r0 >= r1:
            continue
        cx = x0 + (np.arange(c0, c1) + .5) * RES_M; cy = y1 - (np.arange(r0, r1) + .5) * RES_M
        dist = np.hypot(cx[None, :] - x, cy[:, None] - y)
        out[r0:r1, c0:c1] += wt * np.clip((r - dist) / (.2 * r), 0, 1)
    return out


def rock_colour(scene):
    """Regional rock colour for steep stony forest ground: median imagery tint of the scene's exposed rocks (the rock
    layer's own imagery sampling), luminance clamped to a shaded-rock range; neutral grey-brown without rocks."""
    t = [r['tint_linear_rgb'] for r in (scene.get('rocks') or {}).get('instances', []) if 'tint_linear_rgb' in r and not str(r.get('id', '')).startswith('forest:')]
    c = np.median(np.asarray(t), axis=0) if len(t) >= 20 else np.array([.12, .115, .105])
    lum = float(c @ [.2126, .7152, .0722])
    return [round(float(v), 4) for v in c * float(np.clip(lum, .07, .16)) / max(lum, 1e-4)]


def leaf_fall_doy(lat):
    """Main broadleaf leaf-fall day of year (north-hemisphere calendar shifted half a year in the south)."""
    doy = 300. - 1.6 * (abs(lat) - 40.)          # ~ late Oct at 40 deg, early Oct at 55 deg, mid Nov at 30 deg
    doy = float(np.clip(doy, 255., 330.))
    return doy if lat >= 0 else (doy + 182.5) % 365.


def prepare(scene_path):
    scene_path = Path(scene_path)
    scene = json.loads(scene_path.read_text(encoding='utf-8'))
    gm = scene['ground_materials']; sc = gm['surface_classes_v3']; ext = sc['extent_m']
    biome = sc.get('biome', 'temperate')
    w = int(math.ceil((ext['east_m'] - ext['west_m']) / RES_M)); h = int(math.ceil((ext['north_m'] - ext['south_m']) / RES_M))
    x = ext['west_m'] + (np.arange(w) + .5) * (ext['east_m'] - ext['west_m']) / w
    y = ext['north_m'] - (np.arange(h) + .5) * (ext['north_m'] - ext['south_m']) / h
    # woodland prior (needle fraction G, humidity A) from ground_materials.forest_floor
    ff = gm.get('forest_floor')
    if ff:
        prior = _checked_png(ff['file'], ff['sha256'])
        needle_prior = _resample(prior[..., 1], ff['extent_m'], x, y)
        humid = _resample(prior[..., 3], ff['extent_m'], x, y)
    else:
        needle_prior = np.full((h, w), .4, np.float32); humid = np.full((h, w), .3, np.float32)
    t = trees(scene, ext)
    x0, y1 = ext['west_m'], ext['north_m']
    cover_raw = splat_discs(t, x0, y1, w, h, np.ones(len(t)))
    con_raw = splat_discs(t, x0, y1, w, h, t[:, 4]) if len(t) else np.zeros((h, w), np.float32)
    cover = ndimage.gaussian_filter(np.clip(cover_raw, 0, 1), 4. / RES_M)
    local_cover = ndimage.gaussian_filter(np.clip(cover_raw, 0, 1), 1.5 / RES_M)
    tot5 = ndimage.gaussian_filter(cover_raw, 5. / RES_M); con5 = ndimage.gaussian_filter(con_raw, 5. / RES_M)
    local_needle = con5 / np.maximum(tot5, 1e-4)
    evidence = np.clip(tot5 * 2., 0, 1)
    needle = np.clip(evidence * local_needle + (1 - evidence) * needle_prior, 0, 1)
    # Ground moss is a cool-humid forest feature: carpets in temperate rainforest and boreal stands (feather moss also
    # where it is drier), sparse on hot lowland tropical floors (fast litter turnover; moss grows on logs and trunks).
    moss = np.clip(humid * 1.2, 0, 1) * (.2 + .6 * local_cover) * MOSS_CLIMATE.get(biome, 1.)
    if biome in ('boreal', 'arctic_tundra'):
        moss = np.maximum(moss, .3 * local_cover)
    moss *= .35 + .65 * needle   # broadleaf litter smothers ground moss; needle floors carry most of it
    moss = np.minimum(moss, .6)  # never a carpet everywhere: the shader maps potential ~ to area share
    # root-zone proximity: distance to the nearest trunk relative to its root-flare radius
    if len(t):
        seed = np.zeros((h, w), bool); idx = np.full((h, w), -1, np.int64)
        c = ((t[:, 0] - x0) / RES_M).astype(int); r = ((y1 - t[:, 1]) / RES_M).astype(int)
        ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)
        seed[r[ok], c[ok]] = True; idx[r[ok], c[ok]] = np.nonzero(ok)[0]
        if seed.any():
            dist, (ir, ic) = ndimage.distance_transform_edt(~seed, return_indices=True)
            nearest = idx[ir, ic]
            rroot = .25 + .03 * np.clip(t[nearest, 2], 2, 60)
            prox = np.clip(dist * RES_M / (4. * rroot), 0, 1)
        else:
            prox = np.ones((h, w))
    else:
        prox = np.ones((h, w))
    rgba = np.stack([needle, moss, cover, prox], -1)
    rgba = np.rint(np.clip(rgba, 0, 1) * 255).astype(np.uint8)
    target = ROOT / 'data/rasters' / ('forest_floor_v1_' + hashlib.sha256(rgba.tobytes()).hexdigest()[:16] + '.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, 'RGBA').save(target)
    lat = float(scene['origin']['latitude'])
    climate_cold = biome in ('boreal', 'arctic_tundra', 'alpine')
    tropical = biome.startswith('tropical')
    comp = COMPONENTS.get(biome, COMPONENTS['default'])
    arr = json.loads((ROOT / 'data/assets/forest_floor_v1/array_v1.json').read_text(encoding='utf-8'))  # tools/build_forest_floor_array_v1.py
    library = json.loads((ROOT / 'data/assets/surfaces_v3/library_v3.json').read_text(encoding='utf-8'))
    components = {}
    for role, asset in zip(('broadleaf', 'needle', 'moss', 'soil'), comp):
        meta = library['assets'][asset]; sl = arr['scans'][asset]
        components[role] = dict(asset=asset, color_slice=sl['color_slice'], normal_slice=sl['normal_slice'],
                                tile_m=TILE_M.get(asset, float(meta.get('tile_m') or 2.)), mean_linear_rgb=sl['mean_pow22_rgb'])
    colours = dict(broadleaf_aged=PRIOR['broadleaf_tropical' if tropical else 'broadleaf_aged'],
                   broadleaf_fresh=PRIOR['broadleaf_tropical' if tropical else 'broadleaf_fresh'],
                   needle=PRIOR['needle'], moss=PRIOR['moss_cold' if climate_cold else 'moss_humid'],
                   soil=PRIOR['soil_tropical' if tropical else 'soil'], rock=rock_colour(scene))
    key = dict(schema_version=1, generator='tools/prepare_forest_floor_v1.py', generator_sha256=_sha(__file__),
               mask=dict(file=target.relative_to(ROOT).as_posix(), sha256=_sha(target), width=w, height=h, res_m=RES_M),
               extent_m=dict(ext), biome=biome, components=components, colours_linear=colours,
               deciduous=0.0 if tropical else 1.0, leaf_fall_doy=round(leaf_fall_doy(lat), 1),
               sky_occlusion=0.25, canopy_trees=int(len(t)),
               source=dict(forest_floor_sha256=(ff or {}).get('sha256'),
                           canopy_groups_sha256=hashlib.sha256(''.join(g['sha256'] for g in (scene.get('canopy_trees_v1') or {}).get('groups', [])).encode()).hexdigest()),
               stats=dict(mean_needle=round(float(needle.mean()), 3), mean_cover=round(float(cover.mean()), 3), mean_moss=round(float(moss.mean()), 3),
                          root_zone_share=round(float((prox < .25).mean()), 4)),
               channels=dict(r='needle-litter fraction', g='moss potential (habitat humidity x shade)', b='canopy cover (crowns, ~4 m blur)',
                             a='trunk distance / (4 x root-flare radius)'),
               limitations='Appearance priors: litter type follows the rendered (inferred) trees and the woodland prior; moss follows a '
                           'humidity habitat proxy and shade; colours are literature-range priors, not measured. Season from the render date.')
    scene_io_v1.update_scene_keys(scene_path, {'forest_floor_v1': key})
    return key


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('scenes', nargs='+'); a = ap.parse_args()
    for s in a.scenes:
        k = prepare(s)
        print(Path(s).stem, json.dumps({kk: k[kk] for kk in ('biome', 'canopy_trees', 'stats', 'leaf_fall_doy')}))
