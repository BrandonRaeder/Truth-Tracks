"""MIT. Forest floor v1 texture-array slices (GroundClassV3 is at the SM6 64-SRV limit, so every forest-floor scan lives
in ONE Texture2DArray, imported by ground_class_material.ensure_ff_array()).

For each scan in SCANS (CC0, data/assets/surfaces_v3/library_v3.json) two 1024^2 slices are written to
data/assets/forest_floor_v1/: colour (sRGB-encoded RGB; the array is linear, the shader decodes with pow 2.2) and
normal + roughness (R, G = DirectX tangent normal, B = roughness, A = 1). Manifest: slice indices and the pow-2.2 mean
of each colour slice (the shader normalises the scan by it; the scan only gives detail).

Usage: .venv/Scripts/python.exe tools/build_forest_floor_array_v1.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = 20000 * 20000
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/assets/forest_floor_v1'
SIZE = 1024
SCANS = ['dry_decay_leaves', 'ScatteredLeaves009', 'forest_leaves_04', 'Moss001', 'brown_mud_leaves_01', 'forest_ground_04', 'forest_ground_06']


def load(path, mode):
    im = Image.open(ROOT / path)
    if im.mode in ('I;16', 'I;16B', 'I', 'F') or path.lower().endswith('.exr'):
        a = np.asarray(im, np.float32); a = a / max(float(a.max()), 1.)
        im = Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))
    return im.convert(mode).resize((SIZE, SIZE), Image.LANCZOS)


def main():
    lib = json.loads((ROOT / 'data/assets/surfaces_v3/library_v3.json').read_text(encoding='utf-8'))['assets']
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {'size': SIZE, 'slices': [], 'scans': {}, 'license': 'CC0-1.0 (Poly Haven / ambientCG scans; see data/assets/surfaces_v3/ATTRIBUTION.md)'}
    n = len(SCANS)
    for k, asset in enumerate(SCANS):
        spec = lib[asset]; files = spec['files']
        col = load(files['color']['path'], 'RGB')
        nrm = np.asarray(load(files['normal']['path'], 'RGB'), np.uint8).copy()
        if str(spec.get('normal_convention', 'dx')).lower() in ('gl', 'opengl'):
            nrm[..., 1] = 255 - nrm[..., 1]                       # store DirectX convention
        rgh = np.asarray(load(files['roughness']['path'], 'L'), np.uint8)
        nr = np.dstack([nrm[..., 0], nrm[..., 1], rgh, np.full_like(rgh, 255)])
        cpath = OUT / f'slice_{k:02d}_{asset}_color.png'; npath = OUT / f'slice_{n + k:02d}_{asset}_normal_rough.png'
        col.save(cpath); Image.fromarray(nr, 'RGBA').save(npath)
        mean = (np.asarray(col, np.float64) / 255) ** 2.2
        manifest['scans'][asset] = {'color_slice': k, 'normal_slice': n + k, 'mean_pow22_rgb': [round(float(v), 5) for v in mean.reshape(-1, 3).mean(0)]}
    for p in sorted(OUT.glob('slice_*.png')):
        manifest['slices'].append({'file': p.relative_to(ROOT).as_posix(), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
    (OUT / 'array_v1.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    print(json.dumps(manifest['scans'], indent=1))


if __name__ == '__main__':
    main()
