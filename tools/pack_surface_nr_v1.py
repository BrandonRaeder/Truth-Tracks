"""MIT. GroundClassV3 SRV consolidation: pack each surface-library scan's normal (RG, DirectX convention) and roughness (B)
into one linear texture, so a ground class binds two textures (colour + normal/roughness) instead of three.

    pack_surface_nr_v1.py            (CPU; writes data/assets/surfaces_v3/_packed/<asset>_nr.png + packed_nr_v1.json)
    UE import: tools/import_surface_nr_v1.py (T_<asset>_nr under /Game/Materials/SurfacesV3, BC7, linear)

Same scans as tools/ground_class_material.import_library (data/assets/surfaces_v3/ground_class_v3_imports.json); 2048 px
(the class tiles are 1.3-2.7 m: ~1 mm / texel). M_GroundClassV3 reads normal = NT.rg, roughness = NT.b.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'data/assets/surfaces_v3'
OUT = LIB / '_packed'
SIZE = 2048


def load(path, mode):
    im = Image.open(ROOT / path)
    if im.mode in ('I;16', 'I;16B', 'I'):
        a = np.asarray(im, np.float32); a = a / (65535.0 if a.max() > 255 else 255.0)
        im = Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))
    return im.convert(mode).resize((SIZE, SIZE), Image.LANCZOS)


def safe(asset_id):
    return ''.join(c if c.isalnum() else '_' for c in asset_id)


def main():
    lib = json.loads((LIB / 'library_v3.json').read_text(encoding='utf-8'))['assets']
    ids = sorted(json.loads((LIB / 'ground_class_v3_imports.json').read_text(encoding='utf-8'))['imported'])
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {'version': 1, 'tool': 'tools/pack_surface_nr_v1.py', 'size': SIZE, 'channels': 'R,G = normal xy (DirectX, 0..1), B = roughness', 'assets': {}}
    for a in ids:
        files = lib[a]['files']
        n = np.asarray(load(files['normal']['path'], 'RGB'))
        if str(lib[a].get('normal_convention', 'dx')).lower() in ('gl', 'opengl'):
            n = n.copy(); n[..., 1] = 255 - n[..., 1]
        r = np.asarray(load(files['roughness']['path'], 'L'))
        out = np.dstack([n[..., 0], n[..., 1], r])
        p = OUT / f'{safe(a)}_nr.png'
        Image.fromarray(out, 'RGB').save(p)
        manifest['assets'][a] = dict(file=p.relative_to(ROOT).as_posix(), package=f'/Game/Materials/SurfacesV3/T_{safe(a)}_nr',
                                     sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        print(a, flush=True)
    (LIB / 'packed_nr_v1.json').write_text(json.dumps(manifest, indent=1) + '\n')


if __name__ == '__main__':
    main()
