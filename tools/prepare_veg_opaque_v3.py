"""MIT. Scene key vegetation_opaque_v3: render the opaque cut copies (tools/opaque_cutout_v3.py, author_veg_opaque_v3.py)
of the alpha-card shrub / fern meshes used by TruthShrubs / TruthUnderstory (Source/TruthTracks/TruthOpaqueVegV3.h).

Only meshes whose UE-measured cut bounds lie inside the legacy mesh bounds (same local space; the cut only removes
transparent texels) are remapped; placement and the hash-locked catalogs keep using the legacy mesh. Idempotent.
Usage: prepare_veg_opaque_v3.py data/scenes/<name>_classes_v3.json [...]   (-TTOpaqueVegV3Off disables at runtime)
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMPORTS = ROOT / 'data/assets/vegetation_opaque_v3/ue_imports_v3.json'
TOL_M = .01


def remap_table():
    data = json.loads(IMPORTS.read_text())
    out, rejected = {}, {}
    for name, r in data['shrubs'].items():
        b, lb = r['bounds'], r['legacy_bounds']
        inside = all(b['min_m'][k] >= lb['min_m'][k] - TOL_M and b['max_m'][k] <= lb['max_m'][k] + TOL_M for k in range(3))
        (out if inside else rejected)[r['legacy_mesh']] = r['mesh']
    return out, rejected, hashlib.sha256(IMPORTS.read_bytes()).hexdigest()


def prepare(path, table):
    path = Path(path); scene = json.loads(path.read_text(encoding='utf-8'))
    remap, rejected, sha = table
    uses = 'shrubs' in scene or 'understory' in ((scene.get('surroundings') or {}).get('features') or {})
    if not uses or not remap:
        scene.pop('vegetation_opaque_v3', None)
    else:
        scene['vegetation_opaque_v3'] = dict(
            version=1, remap=remap, rejected=sorted(rejected), imports='data/assets/vegetation_opaque_v3/ue_imports_v3.json', imports_sha256=sha,
            scope='Opaque Nanite Foliage (Voxelize) render meshes for alpha-card shrubs/ferns: the same CC0 geometry cut along its '
                  'own alpha; validation and placement keep the legacy catalog meshes.')
    path.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
    return len(scene.get('vegetation_opaque_v3', {}).get('remap', {}))


if __name__ == '__main__':
    t = remap_table()
    print('remap', len(t[0]), 'rejected', t[1])
    for p in sys.argv[1:]:
        print(p, prepare(p, t))
