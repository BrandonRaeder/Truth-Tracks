"""CPU prototype: flag aerial-imagery pixels that are not ground albedo.

NAIP RGB is display-stretched radiance with baked shadows, parked vehicles and
sun glints. Rendering it directly as BaseColor (unknown-surface path in
tools/surface_materials.py / tools/urban_ground_material.py) shows those
transients as coloured smears under 0.6 m-texel magnification, and its DN
scale reads as ~2x too-bright albedo. This module only *measures*; it never
edits a scene, raster or material. Outputs are an exclusion mask suitable for
a surface classifier (exclude, do not inpaint) and per-class statistics.

Mask bits (uint8): 1 baked shadow, 2 vehicle-like saturated compact blob,
4 near-saturated/glint, 8 invalid (outside imagery/NIR validity).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
SHADOW, VEHICLE, GLINT, INVALID = 1, 2, 4, 8


def srgb_to_linear(dn):
    a = np.asarray(dn, dtype=float) / 255.0
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def luminance(linear_rgb):
    return linear_rgb @ np.array([0.2126, 0.7152, 0.0722])


def transient_mask(rgb, nir=None, valid=None, shadow_y=0.05, blue_ratio=1.15,
                   sat_min=0.45, vehicle_max_area_px=60, glint_y=0.80, ndvi_veg=0.3):
    """Return uint8 flags for an HxWx3 uint8 RGB array (optional NIR DN)."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('HxWx3 RGB required')
    dn = rgb.astype(float)
    y = luminance(srgb_to_linear(dn))
    flags = np.zeros(rgb.shape[:2], dtype=np.uint8)
    veg = np.zeros(rgb.shape[:2], dtype=bool)
    if nir is not None:
        nir = np.asarray(nir, dtype=float)
        denom = nir + dn[..., 0]
        veg = (denom > 0) & ((nir - dn[..., 0]) / np.maximum(denom, 1) > ndvi_veg)
    # NAIP shadows are skylight-lit, hence dark and blue-dominant.
    shadow = (y < shadow_y) & (dn[..., 2] > dn[..., 0] * blue_ratio)
    flags[shadow] |= SHADOW
    mx = dn.max(-1)
    sat = (mx - dn.min(-1)) / np.maximum(mx, 1)
    # Vehicles: compact, saturated (or very bright/very dark) non-vegetation blobs.
    candidate = (((sat > sat_min) & (y > 0.02)) | (y > glint_y)) & ~veg
    labels, count = ndimage.label(candidate)
    if count:
        areas = ndimage.sum(candidate, labels, index=np.arange(1, count + 1))
        small = np.zeros(count + 1, dtype=bool)
        small[1:] = areas <= vehicle_max_area_px
        flags[small[labels] & candidate] |= VEHICLE
    flags[(y > glint_y) & ~veg] |= GLINT
    if valid is not None:
        flags[~np.asarray(valid, dtype=bool)] |= INVALID
    return flags


def class_albedo_stats(rgb, class_mask, flags):
    """Median linear luminance of clean (unflagged) pixels inside a class mask."""
    y = luminance(srgb_to_linear(rgb))
    clean = class_mask & (flags == 0)
    if not clean.any():
        return None
    return {'pixels': int(clean.sum()), 'median_linear_y': float(np.median(y[clean])),
            'p90_linear_y': float(np.percentile(y[clean], 90)),
            'flagged_fraction': float(1 - clean.sum() / max(class_mask.sum(), 1))}


def analyse_scene(scene_path, out_png=None):
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8-sig'))
    terrain = scene['terrain']
    rgb = np.asarray(Image.open(ROOT / terrain['imagery_file']).convert('RGB'))
    nir = valid = None
    evidence = scene.get('vegetation_evidence') or {}
    if evidence.get('file') and (ROOT / evidence['file']).exists():
        z = np.load(ROOT / evidence['file'])
        if z['nir'].shape == rgb.shape[:2]:
            nir, valid = z['nir'], z['valid']
    flags = transient_mask(rgb, nir, valid)
    result = {'scene': scene.get('name'), 'imagery_file': terrain['imagery_file'],
              'nir_used': nir is not None, 'pixels': int(flags.size),
              'fractions': {name: float((flags & bit > 0).mean()) for name, bit in
                            (('baked_shadow', SHADOW), ('vehicle_like', VEHICLE), ('glint', GLINT), ('invalid', INVALID))},
              'any_flagged_fraction': float((flags > 0).mean())}
    ground = scene.get('ground_materials') or {}
    if ground.get('mask_file'):
        mask = np.asarray(Image.open(ROOT / ground['mask_file']).convert('RGBA').resize(
            (rgb.shape[1], rgb.shape[0]), Image.NEAREST), dtype=float) / 255
        roles = {'grass': mask[..., 0] > .5, 'soil': mask[..., 1] > .5, 'sand': mask[..., 2] > .5,
                 'unknown_raw_aerial': mask[..., 3] < .05}
        result['classes'] = {k: class_albedo_stats(rgb, v, flags) for k, v in roles.items()}
    if out_png:
        palette = np.zeros((16, 3), dtype=np.uint8)
        palette[SHADOW] = (40, 80, 255); palette[VEHICLE] = (255, 40, 200); palette[GLINT] = (255, 255, 0)
        palette[SHADOW | VEHICLE] = (160, 60, 255); palette[VEHICLE | GLINT] = (255, 140, 0)
        overlay = rgb.copy()
        hit = flags > 0
        overlay[hit] = (0.35 * rgb[hit] + 0.65 * palette[flags[hit] & 7]).astype(np.uint8)
        Image.fromarray(np.concatenate([rgb, overlay], axis=1)).save(out_png)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('scene', type=Path)
    parser.add_argument('--png', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyse_scene(args.scene, args.png), indent=1))
