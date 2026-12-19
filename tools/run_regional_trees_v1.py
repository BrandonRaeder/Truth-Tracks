"""Drive regional trees v1: Blender generation -> contact sheet -> catalog (+ species table after the UE import).

Usage:
  .venv\\Scripts\\python.exe tools\\run_regional_trees_v1.py                 (generate + render + compose + catalog)
  .venv\\Scripts\\python.exe tools\\run_regional_trees_v1.py --compose       (re-compose / re-write catalog only)
  .venv\\Scripts\\python.exe tools\\run_regional_trees_v1.py --species-table (after the UE import + author steps: write
                                                                              data/assets/vegetation_regional_v1/regional_species_v1.json)
  extra args after -- go to the Blender script (e.g. -- --samples 16 --only cypress)

Steps
  0. (once) tools/fetch_regional_tree_textures_v1.py fetch; tools/build_regional_tree_textures_v1.py
  1. Blender 5.0 headless (CPU Cycles) runs tools/generate_regional_trees_v1_blender.py
  2. panels -> reports/screenshots/progress/regional_trees_v1.png (+ regional_trees_v1_lods.png)
  3. data/assets/vegetation_regional_v1/catalog_regional_v1.json + reports/regional_trees_v1.json
  4. UE (one ue_lock call): tools/import_regional_trees_v1.py, tools/author_regional_trees_v1.py,
     tools/verify_regional_trees_v1.py (see tools/run_ue_regional_trees_v1.sh-style command in the docstring of
     tools/import_regional_trees_v1.py)
  5. --species-table: merges the UE-measured bounds (reports/regional_trees_v1_ue_verify.json) with the placement rules
     in tools/regional_species_v1.py (RULES) into regional_species_v1.json.
"""
from tt_paths import BLENDER  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from run_procedural_vegetation_v1 import font  # noqa: E402

OUT = ROOT / 'data/assets/vegetation_regional_v1'
SHOTS = ROOT / 'reports/screenshots/progress'
BLENDER = Path(str(BLENDER))
SCRIPT = ROOT / 'tools/generate_regional_trees_v1_blender.py'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def compose(assets, panels):
    by_sp = {}
    for a in assets:
        by_sp.setdefault(a['species'], []).append(a)
    rows = [p for p in panels if 'species' in p]
    lods = {p['lod_row']: p for p in panels if 'lod_row' in p}
    tw, th, lw = 1300, 731, 1000
    sheet = Image.new('RGB', (tw + lw, len(rows) * (th + 80) + 90), 'white')
    d = ImageDraw.Draw(sheet)
    d.text((20, 20), 'TruthTracks regional trees v1 - left: LOD0 variants a-d; right: LOD0 | LOD1 | LOD2 | LOD3 impostor of variant a '
                     '(Blender 5.0 Cycles; pole = 2 m, figure = 1.75 m)', fill='black', font=font(28))
    for k, p in enumerate(rows):
        y = 90 + k * (th + 80)
        sheet.paste(Image.open(ROOT / p['panel']).convert('RGB').resize((tw, th), Image.LANCZOS), (0, y))
        lp = lods.get(p['assets'][0])
        if lp:
            im = Image.open(ROOT / lp['panel']).convert('RGB')
            im = im.resize((lw, int(lw * im.height / im.width)), Image.LANCZOS)
            sheet.paste(im, (tw, y + (th - im.height) // 2))
        al = by_sp.get(p['species'], [])
        d.text((12, y + th + 4), f"{p['species']}  -  {al[0]['latin'] if al else ''}", fill='black', font=font(26))
        info = '   '.join(f"{a['variant']}: H {a['height_m']:.1f} m, crown {a['crown_diameter_m']:.1f} m, {a['tris_per_lod']['LOD0'] / 1000:.1f}k tris"
                           for a in al)
        d.text((12, y + th + 40), info, fill=(60, 60, 60), font=font(19))
    out = SHOTS / 'regional_trees_v1.png'
    sheet.save(out, optimize=True)
    return out


def catalog(assets, sheet):
    now = datetime.now(timezone.utc).isoformat()
    tex = OUT / 'textures/textures_regional_v1.json'; src = OUT / '_sources/provenance_regional_v1.json'
    cat = {
        'schema': 'truthtracks.vegetation_procedural_catalog.v1', 'generated_utc': now,
        'generator': {'geometry': 'tools/generate_regional_trees_v1_blender.py (reuses tools/generate_procedural_vegetation_v1_blender.py)',
                      'textures': 'tools/build_regional_tree_textures_v1.py', 'sources': 'tools/fetch_regional_tree_textures_v1.py',
                      'driver': 'tools/run_regional_trees_v1.py', 'code_license': 'original project code (no third-party code)'},
        'license': 'Geometry: original procedural output (CC0-1.0). Textures: CC0-1.0 (ambientCG, Poly Haven) and CC0 derivatives / procedural.',
        'conventions': {'units': 'metres', 'up': '+Z', 'pivot': 'base centre at z=0 (ground contact)',
                        'fbx_axes': 'axis_forward=-Y, axis_up=Z, FBX_SCALE_UNITS (project convention)',
                        'lods': 'as vegetation_procedural_v1: LOD0 full, LOD1 ~50 %, LOD2 ~15 %, LOD3 = 3 crossed impostor quads',
                        'materials': 'slot 0 bark (opaque), slot 1 leaf card (masked, two sided); slot_textures name the files per slot; '
                                     'use *_Normal_DX in Unreal (GL variants are for Blender)',
                        'vertex_color_Col': 'R crown AO proxy, G normalised height, B per-element random (wind phase), A hierarchy level (0 trunk .. 1 leaf)',
                        'textures_dir': 'data/assets/vegetation_regional_v1/textures'},
        'texture_manifest': {'path': tex.relative_to(ROOT).as_posix(), 'sha256': sha(tex)},
        'source_provenance': {'path': src.relative_to(ROOT).as_posix(), 'sha256': sha(src)},
        'contact_sheet': {'path': sheet.relative_to(ROOT).as_posix(), 'sha256': sha(sheet)},
        'assets': assets,
    }
    (OUT / 'catalog_regional_v1.json').write_text(json.dumps(cat, indent=2), encoding='utf-8')
    report = {'schema': 'truthtracks.report.regional_trees.v1', 'generated_utc': now,
              'catalog': {'path': 'data/assets/vegetation_regional_v1/catalog_regional_v1.json', 'sha256': sha(OUT / 'catalog_regional_v1.json')},
              'contact_sheet': cat['contact_sheet'],
              'assets': {a['asset_id']: dict(height_m=a['height_m'], crown_diameter_m=a['crown_diameter_m'], tris=a['tris_per_lod']) for a in assets},
              'budgets': {'tree_lod0_max_tris': 60000, 'tree_lod0_ok': all(a['tris_per_lod']['LOD0'] <= 60000 for a in assets)}}
    (ROOT / 'reports/regional_trees_v1.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('assets', len(assets), 'lod0 budget ok', report['budgets']['tree_lod0_ok'], 'sheet', sheet)


def species_table():
    import regional_species_v1 as rs
    ver = json.loads((ROOT / 'reports/regional_trees_v1_ue_verify.json').read_text(encoding='utf-8'))
    table = rs.build_table(ver)
    (OUT / 'regional_species_v1.json').write_text(json.dumps(table, indent=2), encoding='utf-8')
    print('species table', len(table['proxies']), 'proxies ->', OUT / 'regional_species_v1.json')


def main():
    argv = sys.argv[1:]
    if '--species-table' in argv:
        return species_table()
    passthru = argv[argv.index('--') + 1:] if '--' in argv else []
    if '--compose' not in argv:
        log = ROOT / 'reports/benchmark/regional_trees_v1_blender.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(BLENDER), '--factory-startup', '--background', '--disable-autoexec', '--python-exit-code', '1',
               '--python', str(SCRIPT), '--'] + passthru
        with open(log, 'w', encoding='utf-8') as fh:
            r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        if r.returncode:
            raise SystemExit(f'Blender failed ({r.returncode}); see {log}')
    build = json.loads((OUT / '_build/assets_regional_v1.json').read_text(encoding='utf-8'))
    panels = json.loads((OUT / '_build/panels_regional_v1.json').read_text(encoding='utf-8'))
    catalog(build['assets'], compose(build['assets'], panels))


if __name__ == '__main__':
    main()
