"""Drive procedural vegetation v1: Blender generation -> contact sheet -> catalog + report.

Usage:
  .venv\\Scripts\\python.exe tools\\run_procedural_vegetation_v1.py            (full: generate + render + compose)
  .venv\\Scripts\\python.exe tools\\run_procedural_vegetation_v1.py --compose  (only re-compose from existing panels)
  extra args after -- are passed to the Blender script (e.g. -- --samples 16)

Steps
  1. Blender 5.0 headless (CPU Cycles) runs tools/generate_procedural_vegetation_v1_blender.py
     -> FBX LOD0..LOD3 per asset, impostor atlases, per-species render panels, _build/assets_v1.json
  2. Panels are composed with labels into reports/screenshots/progress/procedural_vegetation_v1.png
     (+ procedural_vegetation_v1_lods.png)
  3. data/assets/vegetation_procedural_v1/catalog_v1.json and reports/procedural_vegetation_v1.json are written.
No Unreal process is started.
"""
from tt_paths import BLENDER  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/assets/vegetation_procedural_v1'
SHOTS = ROOT / 'reports/screenshots/progress'
PANELS = SHOTS / 'procedural_vegetation_v1_panels'
BLENDER = Path(str(BLENDER))
SCRIPT = ROOT / 'tools/generate_procedural_vegetation_v1_blender.py'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def font(size):
    for name in ('arialbd.ttf', 'arial.ttf', 'segoeui.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def compose(assets, panels):
    by_sp = {}
    for a in assets:
        by_sp.setdefault(a['species'], []).append(a)
    rows = [p for p in panels if 'species' in p]
    tw, th = 1000, 562
    cols = 3
    n = len(rows)
    sheet = Image.new('RGB', (cols * tw, ((n + cols - 1) // cols) * (th + 70) + 90), 'white')
    d = ImageDraw.Draw(sheet)
    d.text((20, 20), 'TruthTracks procedural vegetation v1 - LOD0, all variants per species (Blender 5.0 Cycles, sun + sky, '
                     'red/white pole = 2 m in 0.5 m bands, grey figure = 1.75 m)', fill='black', font=font(30))
    for k, p in enumerate(rows):
        im = Image.open(ROOT / p['panel']).convert('RGB').resize((tw, th), Image.LANCZOS)
        x, y = (k % cols) * tw, 90 + (k // cols) * (th + 70)
        sheet.paste(im, (x, y))
        sp = p['species']
        al = by_sp.get(sp, [])
        title = f"{sp}  ({len(al)} variants)"
        d.text((x + 12, y + th + 4), title, fill='black', font=font(26))
        info = '  '.join(f"{a['variant']}: {a['height_m']:.1f} m / {a['tris_per_lod']['LOD0'] / 1000:.1f}k" for a in al)
        d.text((x + 12, y + th + 38), info, fill=(60, 60, 60), font=font(17))
    out = SHOTS / 'procedural_vegetation_v1.png'
    sheet.save(out, optimize=True)
    lods = [p for p in panels if 'lod_row' in p]
    out2 = None
    if lods:
        lw, lh = 1200, 600
        sheet2 = Image.new('RGB', (2 * lw, ((len(lods) + 1) // 2) * (lh + 50) + 70), 'white')
        d2 = ImageDraw.Draw(sheet2)
        d2.text((20, 18), 'LOD0 | LOD1 | LOD2 | LOD3 (3-plane impostor) for representative assets', fill='black', font=font(30))
        amap = {a['asset_id']: a for a in assets}
        for k, p in enumerate(lods):
            im = Image.open(ROOT / p['panel']).convert('RGB').resize((lw, lh), Image.LANCZOS)
            x, y = (k % 2) * lw, 70 + (k // 2) * (lh + 50)
            sheet2.paste(im, (x, y))
            a = amap[p['lod_row']]
            d2.text((x + 12, y + lh + 8), f"{p['lod_row']}: " + ' / '.join(f"{k2} {v}" for k2, v in a['tris_per_lod'].items()) + ' tris',
                    fill='black', font=font(22))
        out2 = SHOTS / 'procedural_vegetation_v1_lods.png'
        sheet2.save(out2, optimize=True)
    return out, out2


def main():
    argv = sys.argv[1:]
    passthru = argv[argv.index('--') + 1:] if '--' in argv else []
    log = ROOT / 'reports/benchmark/procedural_vegetation_v1_blender.log'
    if '--compose' not in argv:
        cmd = [str(BLENDER), '--factory-startup', '--background', '--disable-autoexec', '--python-exit-code', '1',
               '--python', str(SCRIPT), '--'] + passthru
        with open(log, 'w', encoding='utf-8') as fh:
            r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        if r.returncode:
            raise SystemExit(f'Blender failed ({r.returncode}); see {log}')
    build = json.loads((OUT / '_build/assets_v1.json').read_text(encoding='utf-8'))
    panels = json.loads((OUT / '_build/panels_v1.json').read_text(encoding='utf-8'))
    assets = build['assets']
    sheet, lodsheet = compose(assets, panels)
    tex = json.loads((OUT / 'textures/textures_v1.json').read_text(encoding='utf-8'))
    src = json.loads((OUT / '_sources/provenance_v1.json').read_text(encoding='utf-8'))
    now = datetime.now(timezone.utc).isoformat()
    catalog = {
        'schema': 'truthtracks.vegetation_procedural_catalog.v1', 'generated_utc': now,
        'generator': {'geometry': 'tools/generate_procedural_vegetation_v1_blender.py', 'textures': 'tools/build_vegetation_textures_v1.py',
                      'sources': 'tools/fetch_vegetation_textures_v1.py', 'driver': 'tools/run_procedural_vegetation_v1.py',
                      'blender': build['blender'], 'code_license': 'original project code (no third-party code)'},
        'license': 'Geometry: original procedural output. Textures: CC0-1.0 (ambientCG, Poly Haven) and CC0 derivatives / procedural.',
        'conventions': {'units': 'metres', 'up': '+Z', 'pivot': 'base centre at z=0 (ground contact)',
                        'fbx_axes': 'axis_forward=-Y, axis_up=Z, FBX_SCALE_UNITS (project convention)',
                        'lods': 'separate FBX per LOD: LOD0 full, LOD1 ~45-50 %, LOD2 ~10-20 % (skeleton decimation: fewer rings/sides, '
                                'smallest branch order dropped, fewer/larger leaf cards), LOD3 = 3 crossed impostor quads (where present)',
                        'materials': 'slot 0 bark/stem, slot 1 leaf/card atlas, further slots per asset (fruit, plume, wire, post...); '
                                     'leaf/blade/frond/impostor materials need Masked blend + Two Sided in Unreal; '
                                     'use *_Normal_DX in Unreal (GL variants are for Blender)',
                        'vertex_color_Col': 'R crown AO proxy, G normalised height, B per-element random (wind phase), A hierarchy level (0 trunk .. 1 leaf)',
                        'textures_dir': 'data/assets/vegetation_procedural_v1/textures (relative paths ../textures in FBX)'},
        'biome_keys': ['tropical_rainforest', 'tropical_savanna', 'arid_desert', 'mediterranean', 'temperate', 'boreal', 'arctic_tundra', 'alpine', 'wetland'],
        'texture_manifest': {'path': 'data/assets/vegetation_procedural_v1/textures/textures_v1.json', 'sha256': sha(OUT / 'textures/textures_v1.json')},
        'source_provenance': {'path': 'data/assets/vegetation_procedural_v1/_sources/provenance_v1.json', 'sha256': sha(OUT / '_sources/provenance_v1.json')},
        'assets': assets,
    }
    (OUT / 'catalog_v1.json').write_text(json.dumps(catalog, indent=2), encoding='utf-8')
    species = {}
    for a in assets:
        s = species.setdefault(a['species'], {'variants': 0, 'height_m': [1e9, 0], 'tris': {}})
        s['variants'] += 1
        s['height_m'] = [round(min(s['height_m'][0], a['height_m']), 2), round(max(s['height_m'][1], a['height_m']), 2)]
        for k, v in a['tris_per_lod'].items():
            lo, hi = s['tris'].get(k, [1e9, 0])
            s['tris'][k] = [min(lo, v), max(hi, v)]
    report = {
        'schema': 'truthtracks.report.procedural_vegetation.v1', 'generated_utc': now,
        'catalog': {'path': 'data/assets/vegetation_procedural_v1/catalog_v1.json', 'sha256': sha(OUT / 'catalog_v1.json')},
        'contact_sheet': {'path': sheet.relative_to(ROOT).as_posix(), 'sha256': sha(sheet)},
        'lod_sheet': {'path': lodsheet.relative_to(ROOT).as_posix(), 'sha256': sha(lodsheet)} if lodsheet else None,
        'panels': panels, 'blender_log': 'reports/benchmark/procedural_vegetation_v1_blender.log',
        'asset_count': len(assets), 'fbx_count': sum(len(a['lods']) for a in assets),
        'source_download_bytes': src['total_bytes'], 'species': species,
        'budgets': {'tree_lod0_max_tris': 60000, 'crop_cluster_lod0_max_tris': 2000,
                    'tree_lod0_ok': all(a['tris_per_lod']['LOD0'] <= 60000 for a in assets),
                    'crop_lod0_ok': all(a['tris_per_lod']['LOD0'] <= 2000 for a in assets if a['species'] in ('corn', 'wheat', 'rice', 'reeds'))},
        'build_seconds': build['seconds'],
    }
    (ROOT / 'reports/procedural_vegetation_v1.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('assets', len(assets), 'sheet', sheet)


if __name__ == '__main__':
    main()
