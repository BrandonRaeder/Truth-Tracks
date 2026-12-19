"""Drive grass clumps v1: textures (optional) -> Blender generation/renders -> contact sheet -> grass_catalog_v1.json + report.

Usage:
  .venv\\Scripts\\python.exe tools\\run_grass_clumps_v1.py [--textures] [--compose] [-- <blender args, e.g. --types tallgrass_prairie --samples 32>]
No Unreal process is started; Blender renders with CPU Cycles only.
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_procedural_vegetation_v1 import font, sha, BLENDER  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/assets/vegetation_procedural_v1'
SHOTS = ROOT / 'reports/screenshots/progress'


def compose(assets, panels):
    tw, th = 900, 450
    head = 90
    sheet = Image.new('RGB', (3 * tw, head + len(panels) * (th + 46)), 'white')
    d = ImageDraw.Draw(sheet)
    d.text((16, 12), 'TruthTracks grass clumps v1 - per biome: 5 variants (LOD0) | close-up | 6 m field at suggested density, camera 1.6 m',
           fill='black', font=font(28))
    d.text((16, 50), 'Scale: red/white pole and ground bar = 1 m in 10 cm bands.  Blender 5.0 Cycles (CPU), sun + sky.', fill=(60, 60, 60), font=font(22))
    by = {}
    for a in assets:
        by.setdefault(a['type'], []).append(a)
    for r, p in enumerate(panels):
        y = head + r * (th + 46)
        for c, key in enumerate(('variants', 'closeup', 'field')):
            im = Image.open(ROOT / p[key]).convert('RGB').resize((tw, th), Image.LANCZOS)
            sheet.paste(im, (c * tw, y))
        al = by.get(p['type'], [])
        info = '  '.join(f"{a['variant']}: {a['height_m']:.2f} m/{a['tris_per_lod']['LOD0']}t" for a in al)
        d.text((10, y + th + 6), p['type'], fill='black', font=font(24))
        if al:
            d.text((330, y + th + 12), info + f"   density {al[0]['density_per_m2']}/m2", fill=(60, 60, 60), font=font(18))
    out = SHOTS / 'grass_clumps_v1.png'
    sheet.save(out, optimize=True)
    return out


def main():
    argv = sys.argv[1:]
    passthru = argv[argv.index('--') + 1:] if '--' in argv else []
    own = argv[:argv.index('--')] if '--' in argv else argv
    if '--textures' in own:
        subprocess.run([sys.executable, str(ROOT / 'tools/build_grass_textures_v1.py')], cwd=ROOT, check=True)
    log = ROOT / 'reports/benchmark/grass_clumps_v1_blender.log'
    if '--compose' not in own:
        cmd = [str(BLENDER), '--factory-startup', '--background', '--disable-autoexec', '--python-exit-code', '1',
               '--python', str(ROOT / 'tools/generate_grass_clumps_v1_blender.py'), '--'] + passthru
        with open(log, 'w', encoding='utf-8') as fh:
            r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        if r.returncode:
            raise SystemExit(f'Blender failed ({r.returncode}); see {log}')
    build = json.loads((OUT / '_build/grass_assets_v1.json').read_text(encoding='utf-8'))
    panels = json.loads((OUT / '_build/grass_panels_v1.json').read_text(encoding='utf-8'))
    assets = build['assets']
    sheet = compose(assets, panels)
    now = datetime.now(timezone.utc).isoformat()
    cat = {
        'schema': 'truthtracks.vegetation_procedural_catalog.v1', 'subset': 'grass_clumps', 'generated_utc': now,
        'generator': {'geometry': 'tools/generate_grass_clumps_v1_blender.py', 'textures': 'tools/build_grass_textures_v1.py',
                      'sources': 'tools/fetch_vegetation_textures_v1.py', 'driver': 'tools/run_grass_clumps_v1.py', 'blender': build['blender']},
        'license': 'Geometry: original procedural output. Textures: generated (CC0) + CC0 ambientCG Foliage002/003 (seed heads).',
        'conventions': {'units': 'metres', 'up': '+Z', 'pivot': 'clump base centre at z=0', 'fbx_axes': 'axis_forward=-Y, axis_up=Z, FBX_SCALE_UNITS',
                        'lods': 'LOD0 <= 1500 tris; LOD1 ~45 % of cards (1.15x wider, fewer rows); LOD2 ~18 % of cards (1.35x wider, single quad)',
                        'materials': 'M_grass_<type>_Leaf and M_grass_<type>_Panicle: masked + two-sided; use *_Normal_DX in Unreal',
                        'vertex_color_Col': 'R AO proxy (dark at base), G normalised height (wind weight), B per-card random, A 1',
                        'density_per_m2': 'suggested clump instances per m2 for a closed stand of that type'},
        'texture_manifest': {'path': 'data/assets/vegetation_procedural_v1/textures/textures_v1.json', 'sha256': sha(OUT / 'textures/textures_v1.json')},
        'assets': assets,
    }
    (OUT / 'grass_catalog_v1.json').write_text(json.dumps(cat, indent=2), encoding='utf-8')
    types = {}
    for a in assets:
        s = types.setdefault(a['type'], {'variants': 0, 'height_m': [9, 0], 'tris_lod0': [99999, 0], 'density_per_m2': a['density_per_m2']})
        s['variants'] += 1
        s['height_m'] = [min(s['height_m'][0], a['height_m']), max(s['height_m'][1], a['height_m'])]
        s['tris_lod0'] = [min(s['tris_lod0'][0], a['tris_per_lod']['LOD0']), max(s['tris_lod0'][1], a['tris_per_lod']['LOD0'])]
    rep = {'schema': 'truthtracks.report.grass_clumps.v1', 'generated_utc': now,
           'catalog': {'path': 'data/assets/vegetation_procedural_v1/grass_catalog_v1.json', 'sha256': sha(OUT / 'grass_catalog_v1.json')},
           'contact_sheet': {'path': sheet.relative_to(ROOT).as_posix(), 'sha256': sha(sheet)}, 'panels': panels,
           'asset_count': len(assets), 'fbx_count': sum(len(a['lods']) for a in assets), 'types': types,
           'budget_lod0_max_tris': 1500, 'budget_ok': all(a['tris_per_lod']['LOD0'] <= 1500 for a in assets),
           'blender_log': 'reports/benchmark/grass_clumps_v1_blender.log'}
    (ROOT / 'reports/grass_clumps_v1.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    print('assets', len(assets), 'sheet', sheet)


if __name__ == '__main__':
    main()
