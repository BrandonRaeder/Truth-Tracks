"""MIT. Satellite-derived shallow-water bathymetry + seabed albedo fallback for derived scenes.

Where no measured bathymetry exists (no `terrain_bathymetry`), the core ocean renders as a bottomless navy plane.
This estimates an *unmeasured, display-only* seabed from the scene's own optical imagery (Sentinel-2 TCI / NAIP):

  depth   Stumpf et al. (2003) log-ratio model  r = ln(n*B) / ln(n*G), calibrated without soundings:
          water next to the mapped shoreline -> SHORE_DEPTH_M, optically deep water (darkest, blue-dominant)
          -> DEEP_SAT_M / turbidity (turbidity from the deep water's green/blue); linear in r between, clamped; shore taper (beach slope prior); foam/surf pixels are
          reef crest (shallow); beyond the optically-deep edge depth grows with a fixed slope prior (no open
          global bathymetry offline - GEBCO not bundled).
  albedo  Bottom reflectance by inverting the water column that M_SatelliteSeabedV1 applies (Kd attenuation over
          the sun + view path, body colour = photographed optically-deep water) at nadir; green-channel brightness ->
          sand / coral rubble / seagrass palette, keeping part of the measured hue where the water column is thin.

Writes key `satellite_bathymetry_v1` (depth per runtime-water vertex as float32 .bin + albedo PNG + optics) and
re-caps `water_surfaces.shore_fade` by the estimated depth. Parents / hash-locked layers are never touched.
Usage: prepare_satellite_bathymetry_v1.py <scene_name_or_path> [--preview out.png] [--dry-run]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path('data/rasters/satellite_bathymetry_v1')
GRID_M = 4.0
SHORE_DEPTH_M = 0.8
DEEP_SAT_M = 20.0          # optically deep depth at clear-water Kd; scales 1/turbidity
DEEP_SLOPE = 0.10          # m depth per m offshore of the optically-deep edge (fore-reef slope prior)
DEEP_MAX_M = 30.0          # (x 1/turbidity)
MIN_DEPTH_M = 0.2
BEACH_SLOPE = 0.10         # max depth gain per m from the shoreline
# Water column applied by the seabed material (M_SatelliteSeabedV1): diffuse attenuation Kd of clear tropical water
# (per m of light path), path = depth * (SUN_PATH + 1/cos(view)); colour -> bottom*T + body*(1-T), body = the
# photographed optically-deep water colour. The runtime water surface (reflections, waves) is unchanged.
CLEAR_KD_PER_M = (0.62, 0.045, 0.022)   # clearest oceanic water (Jerlov I/IA-like); scaled per scene by measured turbidity
CLEAR_GB = 0.14                           # green/blue of the photographed optically-deep water at that clarity
SUN_PATH = 1.1
SAND = np.array([0.62, 0.56, 0.44]); RUBBLE = np.array([0.36, 0.31, 0.24]); SEAGRASS = np.array([0.07, 0.09, 0.045])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def estimate(scene):
    t = scene['terrain']; ws = scene['water_surfaces']
    W, E, S, N = t['west_m'], t['east_m'], t['south_m'], t['north_m']
    ix = scene['terrain']['imagery_extent_m']
    from imagery_deghost_v1 import core_imagery_path   # de-ghosted core when bound: hulls are not seabed
    img = np.asarray(Image.open(ROOT / core_imagery_path(scene)).convert('RGB'), dtype=np.float64) / 255.0
    lin = srgb_decode(img)   # the project treats imagery as sRGB-encoded albedo
    ih, iw = img.shape[:2]
    v = np.asarray(ws['vertices'], dtype=np.float64)
    water_z = float(np.median(v[:, 2]))
    # Output grid (cell centres) over the core terrain extent.
    gw, gh = int(np.ceil((E - W) / GRID_M)), int(np.ceil((N - S) / GRID_M))
    gx = W + (np.arange(gw) + .5) * (E - W) / gw; gy = N - (np.arange(gh) + .5) * (N - S) / gh
    # Water mask from runtime-water vertices (2 m grid incl. exact shoreline vertices).
    col = np.clip(((v[:, 0] - W) / (E - W) * gw).astype(int), 0, gw - 1); row = np.clip(((N - v[:, 1]) / (N - S) * gh).astype(int), 0, gh - 1)
    water = np.zeros((gh, gw), bool); water[row, col] = True
    water = ndimage.binary_closing(water, iterations=1, border_value=1)
    # Distance to the mapped shoreline; the core border is open water, not shore.
    pad = np.pad(water, 4, constant_values=True)
    shore_d = ndimage.distance_transform_edt(pad)[4:-4, 4:-4] * GRID_M
    # Imagery-pixel coordinates of grid centres.
    yy, xx = np.meshgrid(gy, gx, indexing='ij')
    pc = (xx - ix['west_m']) / (ix['east_m'] - ix['west_m']) * iw - .5
    pr = (ix['north_m'] - yy) / (ix['north_m'] - ix['south_m']) * ih - .5
    # ---- work at imagery resolution ----
    icx = ix['west_m'] + (np.arange(iw) + .5) * (ix['east_m'] - ix['west_m']) / iw
    icy = ix['north_m'] - (np.arange(ih) + .5) * (ix['north_m'] - ix['south_m']) / ih
    IY, IX = np.meshgrid(icy, icx, indexing='ij')
    gcol = np.clip(((IX - W) / (E - W) * gw).astype(int), 0, gw - 1); grow = np.clip(((N - IY) / (N - S) * gh).astype(int), 0, gh - 1)
    inside = (IX > W) & (IX < E) & (IY > S) & (IY < N)
    wfrac = ndimage.uniform_filter(water.astype(float), size=3)[grow, gcol]
    iwater = inside & (wfrac > .99)
    ishore = ndimage.distance_transform_edt(np.pad(water, 4, constant_values=True))[4:-4, 4:-4][grow, gcol] * GRID_M
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    mx = img.max(-1); mn = img.min(-1)
    foam = iwater & (mx > .55) & (mn / np.maximum(mx, 1e-3) > .62)        # surf on the reef crest / whitecaps
    glint = iwater & (R > .5) & ~foam
    bad = foam | glint
    ratio = np.log(1000 * np.maximum(B, 1 / 255)) / np.log(1000 * np.maximum(G, 1 / 255))
    # Fill foam/glint ratios from nearest clean water pixel.
    idx = ndimage.distance_transform_edt(bad | ~iwater, return_distances=False, return_indices=True)
    ratio_f = ratio[idx[0], idx[1]]
    ratio_f = np.where(iwater, ndimage.gaussian_filter(np.where(iwater, ratio_f, 0), .6) / np.maximum(ndimage.gaussian_filter(iwater.astype(float), .6), 1e-3), ratio_f)
    clean = iwater & ~bad
    gdeep = np.percentile(G[clean], 3); glag = np.percentile(G[clean], 90)
    deep_px = clean & (G < gdeep + .12 * (glag - gdeep)) & (B > G)
    near_shore = clean & (ishore > 6) & (ishore < 30)
    if deep_px.sum() < 20 or near_shore.sum() < 10:
        raise ValueError('satellite bathymetry: not enough optically deep or shoreline water pixels to calibrate')
    r0 = float(np.median(ratio_f[near_shore])); rd = float(np.median(ratio_f[deep_px]))
    if rd - r0 < .05:
        raise ValueError(f'satellite bathymetry: log-ratio range too small (shore {r0:.3f}, deep {rd:.3f}) - turbid or uniform water')
    # Water clarity from the data: greener optically-deep water (chlorophyll/sediment/CDOM) => higher Kd, shallower
    # optical-depth limit. No per-location constants.
    body = np.array([np.median(c[deep_px]) for c in (lin[..., 0], lin[..., 1], lin[..., 2])])
    turbidity = float(np.clip((body[1] / max(body[2], 1e-4)) / CLEAR_GB, 1.0, 6.0))
    kd = np.array(CLEAR_KD_PER_M) * np.array([1 + .2 * (turbidity - 1), turbidity, turbidity])
    deep_sat = max(DEEP_SAT_M / turbidity, 3.0); deep_max = max(DEEP_MAX_M / turbidity, deep_sat * 1.2)
    depth_i = SHORE_DEPTH_M + np.clip((ratio_f - r0) / (rd - r0), 0, 1) * (deep_sat - SHORE_DEPTH_M)
    # Optically deep region (connected to the darkest water) saturates; grow depth offshore of its edge.
    deep_mask = iwater & (ndimage.gaussian_filter(G, .8) < gdeep + .18 * (glag - gdeep))
    deep_mask = ndimage.binary_opening(deep_mask, iterations=1)
    into = ndimage.distance_transform_edt(deep_mask) * ((ix['east_m'] - ix['west_m']) / iw)
    depth_i = np.where(deep_mask, np.minimum(deep_sat + DEEP_SLOPE * into, deep_max), depth_i)
    depth_i = np.where(foam & ~deep_mask, np.minimum(depth_i, 0.8), depth_i)
        # Fill non-water imagery pixels (land) with nearest water depth for smooth interpolation.
    idx = ndimage.distance_transform_edt(~iwater, return_distances=False, return_indices=True)
    depth_fill = depth_i[idx[0], idx[1]]
    # ---- bottom albedo: invert the seabed material's water column at nadir ----
    T = np.exp(-kd[None, None, :] * (SUN_PATH + 1.0) * depth_fill[..., None])
    obs = lin.copy(); obs[bad] = np.nan
    bottom = (obs - body * (1 - T)) / np.maximum(T, 1e-3)
    shallow_sand = clean & (depth_fill < 2.5) & (ishore > 6)
    gscale = SAND[1] / max(np.percentile(bottom[..., 1][shallow_sand], 85), 1e-3) if shallow_sand.sum() > 5 else 1.0
    gscale = float(np.clip(gscale, .5, 2.0))
    bright = np.clip(bottom[..., 1] * gscale / SAND[1], 0, 1.25)                 # 1 = clean sand
    bright = np.where(np.isnan(bright), 1.0, bright)
    pal = np.where(bright[..., None] > .55, RUBBLE + (SAND - RUBBLE) * np.clip((bright[..., None] - .55) / .4, 0, 1),
                   SEAGRASS + (RUBBLE - SEAGRASS) * np.clip((bright[..., None] - .12) / .43, 0, 1))
    # Thin water column: keep part of the photographed hue (normalised to the palette luminance).
    trust = (np.clip(1.6 - depth_fill, 0, 1) * (~bad))[..., None]
    meas = np.where(np.isnan(bottom), pal, np.clip(bottom * gscale, 0, 1))
    lum = lambda c: c @ np.array([.2126, .7152, .0722])
    meas = meas * (lum(pal) / np.maximum(lum(meas), 1e-3))[..., None]
    alb = pal * (1 - trust * .5) + meas * trust * .5
    alb = np.where(foam[..., None] & ~deep_mask[..., None], np.array([.55, .52, .46]), alb)
    alb = np.where(deep_mask[..., None], body, alb)   # optically deep: the bottom is not seen; keep the body colour
    alb_fill = alb[idx[0], idx[1]]
    # ---- resample to the 4 m output grid ----
    coords = np.array([pr.ravel(), pc.ravel()])
    depth = ndimage.map_coordinates(ndimage.gaussian_filter(depth_fill, .5), coords, order=3, mode='nearest').reshape(gh, gw)
    depth = np.minimum(depth, MIN_DEPTH_M + BEACH_SLOPE * shore_d)
    depth = np.clip(depth, MIN_DEPTH_M, deep_max)
    albedo = np.stack([ndimage.map_coordinates(alb_fill[..., c], coords, order=1, mode='nearest').reshape(gh, gw) for c in range(3)], -1)
    stats = dict(ratio_shore=round(r0, 4), ratio_optically_deep=round(rd, 4), optically_deep_green=round(float(gdeep), 4),
                 shallow_pixels=int(near_shore.sum()), deep_pixels=int(deep_px.sum()), foam_pixels=int(foam.sum()),
                 glint_pixels=int(glint.sum()), albedo_gain=round(float(gscale), 4), turbidity=round(turbidity, 3), optically_deep_m=round(deep_sat, 2), max_depth_m=round(deep_max, 2), body_linear=[round(float(x), 5) for x in body])
    return dict(depth=depth, albedo=np.clip(albedo, 0, 1), water=water, grid=(gw, gh), extent=dict(west_m=W, east_m=E, south_m=S, north_m=N),
                water_z=water_z, vertices=v, stats=stats, body=body, kd=kd)


def sample_vertices(res):
    d, (gw, gh), e, v = res['depth'], res['grid'], res['extent'], res['vertices']
    c = (v[:, 0] - e['west_m']) / (e['east_m'] - e['west_m']) * gw - .5
    r = (e['north_m'] - v[:, 1]) / (e['north_m'] - e['south_m']) * gh - .5
    return ndimage.map_coordinates(d, [r, c], order=1, mode='nearest').astype(np.float32)


def srgb_decode(x):
    return np.where(x <= .04045, x / 12.92, np.power((x + .055) / 1.055, 2.4))


def srgb(x):
    return np.where(x <= .0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - .055)


def apply(scene, stem, preview=None, dry_run=False):
    """Add/refresh `satellite_bathymetry_v1` on a derived scene dict (rasters written under data/rasters). Returns a summary."""
    if (scene.get('terrain_bathymetry') or {}).get('vertex_overrides'):
        scene.pop('satellite_bathymetry_v1', None)
        return dict(scene=stem, skipped='measured terrain_bathymetry present; satellite fallback not needed')
    if not (scene.get('water_surfaces') or {}).get('vertices'):
        scene.pop('satellite_bathymetry_v1', None)
        return dict(scene=stem, skipped='no runtime coastal water')
    res = estimate(scene)
    per_vertex = sample_vertices(res)
    gw, gh = res['grid']
    alb8 = (srgb(res['albedo']) * 255 + .5).astype(np.uint8)
    if preview:   # depth | albedo | nadir appearance predicted by the seabed water-column model
        d = res['depth']; dz = np.clip(np.log1p(d) / np.log1p(d.max()), 0, 1)
        dimg = (np.stack([1 - dz, 1 - dz * .6, np.ones_like(dz)], -1) * 255 * res['water'][..., None]).astype(np.uint8)
        T = np.exp(-res['kd'] * (SUN_PATH + 1) * d[..., None])
        sim = (srgb(np.clip(res['albedo'] * T + res['body'] * (1 - T), 0, 1)) * 255 * res['water'][..., None]).astype(np.uint8)
        prev = Image.new('RGB', (gw * 3, gh))
        for i, im in enumerate((dimg, alb8, sim)):
            prev.paste(Image.fromarray(im), (gw * i, 0))
        prev.save(preview)
    if dry_run:
        return dict(scene=stem, dry_run=True, depth_range_m=[float(per_vertex.min()), float(per_vertex.max())], **res['stats'])
    out = ROOT / OUT_DIR; out.mkdir(parents=True, exist_ok=True)
    blob = per_vertex.astype('<f4').tobytes(); h = hashlib.sha256(blob).hexdigest()
    depth_file = OUT_DIR / f'{stem}_depth_{h[:16]}.bin'; (ROOT / depth_file).write_bytes(blob)
    tmp = out / f'tmp_albedo_{stem}.png'; Image.fromarray(alb8, 'RGB').save(tmp, optimize=True)
    ah = sha(tmp); albedo_file = OUT_DIR / f'{stem}_albedo_{ah[:16]}.png'; tmp.replace(ROOT / albedo_file)
    scene['satellite_bathymetry_v1'] = dict(
        schema_version=1, status='estimated_unmeasured', display_only=True,
        method='Stumpf log-ratio ln(1000B)/ln(1000G) on scene imagery; shoreline/optically-deep self-calibration; '
               'foam = reef crest; slope prior beyond optically deep edge; bottom albedo by inverting the seabed water-column model',
        source_imagery_file=__import__('imagery_deghost_v1').core_imagery_path(scene), source_imagery_sha256=sha(ROOT / __import__('imagery_deghost_v1').core_imagery_path(scene)),
        water_level_local_m=res['water_z'], vertex_count=int(len(per_vertex)),
        depth_file=depth_file.as_posix(), depth_sha256=h, depth_encoding='float32 little-endian metres below water level, one per water_surfaces vertex',
        albedo_file=albedo_file.as_posix(), albedo_sha256=ah, albedo_width=gw, albedo_height=gh, extent_m=res['extent'],
        depth_range_m=[round(float(per_vertex.min()), 3), round(float(per_vertex.max()), 3)],
        water_column=dict(attenuation_per_m=[round(float(x), 5) for x in res['kd']], sun_path=SUN_PATH, body_albedo_linear=[round(float(x), 5) for x in res['body']],
                          scope='Kd = clear-ocean prior x turbidity from the photographed optically-deep water colour (G/B); body = that colour. Applied by M_SatelliteSeabedV1.'),
        calibration=dict(shore_depth_m=SHORE_DEPTH_M, clear_optically_deep_m=DEEP_SAT_M, deep_slope=DEEP_SLOPE, clear_kd_per_m=list(CLEAR_KD_PER_M),
                         beach_slope=BEACH_SLOPE, grid_m=GRID_M, **res['stats']),
        limitations=['No soundings: absolute depths are a calibrated prior (shore ~0.8 m, optically deep ~20 m / turbidity), relative structure from imagery.',
                     'Turbid/kelp/shadowed water breaks the log-ratio assumption; the tool refuses when the ratio range is too small.',
                     '10 m imagery: reef structure below ~20 m wavelength is not resolved. No GEBCO offline: deep limit is a slope prior.'])
    # Shallow lagoon waves: cap macro-wave displacement by the estimated depth (water_depth_fade_v1 reads this key).
    import water_depth_fade_v1
    water_depth_fade_v1.apply(scene)
    return dict(scene=stem, depth_file=depth_file.as_posix(), albedo_file=albedo_file.as_posix(),
                depth_range_m=scene['satellite_bathymetry_v1']['depth_range_m'], **res['stats'])


def main():
    p = argparse.ArgumentParser(); p.add_argument('scene'); p.add_argument('--preview', type=Path); p.add_argument('--dry-run', action='store_true'); a = p.parse_args()
    path = Path(a.scene)
    if not path.exists():
        path = ROOT / 'data/scenes' / (a.scene + '.json')
    if not path.stem.endswith('_classes_v3'):
        raise SystemExit('refusing: only derived *_classes_v3 scenes are written')
    scene = json.loads(path.read_text(encoding='utf-8'))
    had = 'satellite_bathymetry_v1' in scene
    summary = apply(scene, path.stem, a.preview, a.dry_run)
    if not a.dry_run and ('skipped' not in summary or had):
        path.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    sys.exit(main())
