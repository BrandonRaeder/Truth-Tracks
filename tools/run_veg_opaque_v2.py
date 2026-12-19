"""Drive opaque vegetation v2 (Nanite Foliage-ready geometry): palettes -> Blender geometry/panels -> top-view colour
estimate -> catalog data/assets/vegetation_opaque_v2/catalog_v2.json + contact sheet.

Usage: .venv\\Scripts\\python.exe tools\\run_veg_opaque_v2.py [--palettes-only] [--no-blender] [-- <blender args: --only grass,corn --no-render>]
No Unreal process; Blender CPU only.

Palette textures (T_v2pal_<atlas>.png, 64 x 32, sRGB, row 0 = tip, last row = base): the colours of the opaque texels of
the v1 alpha atlas. Entry k = a narrow random vertical window of the atlas (one blade's colour run, base -> tip), falling
back to the atlas row mean where the window has no opaque texels, so the v2 geometry carries the v1 colour distribution.
Top-view mean colour (blade_mean_top_lin) = mean linear albedo of what a nadir camera sees of the clump (z-buffer of
the exported triangles x palette), used to normalise per-instance imagery colour (prepare_crop_scatter_v1.py).
"""
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from run_procedural_vegetation_v1 import BLENDER, font  # noqa: E402

V1TEX = ROOT / 'data/assets/vegetation_procedural_v1/textures'
OUT = ROOT / 'data/assets/vegetation_opaque_v2'
PAL = OUT / 'palettes'
SHOTS = ROOT / 'reports/screenshots/progress'
NPAL, NV = 64, 32
ATLASES = ['corn_Leaf', 'rice_Leaf', 'reed_Leaf', 'rice_Panicle', 'wheat_Ear', 'palm_coconut_Frond', 'palm_date_Frond'] + \
          [f'grass_{t}_{p}' for t in ('temperate_lawn', 'temperate_meadow', 'tallgrass_prairie', 'savanna_tussock', 'arid_sparse',
                                      'alpine_tussock', 'tundra_sedge', 'wetland_sedge') for p in ('Leaf', 'Panicle')]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def palette(name, seed):
    src = V1TEX / f'T_{name}_BaseColor.png'
    if not src.exists():
        return None
    a = np.asarray(Image.open(src).convert('RGBA'), dtype=np.float32) / 255
    h, w = a.shape[:2]
    lin = a[..., :3] ** 2.2; op = a[..., 3] > .5
    rng = np.random.default_rng(seed)
    bands = np.array_split(np.arange(h)[::-1], NV)       # band 0 = atlas bottom (blade base)
    row_mean = []
    for b in bands:
        m = op[b]
        row_mean.append(lin[b][m].mean(0) if m.sum() >= 16 else None)
    last = next(x for x in row_mean if x is not None)
    for i, x in enumerate(row_mean):                       # bands without opaque texels: carry the band below
        row_mean[i] = last = (x if x is not None else last)
    pal = np.zeros((NV, NPAL, 3), np.float32)
    ww = max(4, w // 24)
    for k in range(NPAL):
        x0 = int(rng.integers(0, w - ww)); prev = None
        for i, b in enumerate(bands):
            m = op[b, x0:x0 + ww]
            c = lin[b, x0:x0 + ww][m].mean(0) if m.sum() >= 6 else None
            c = c if c is not None else (prev if prev is not None and i > 0 else row_mean[i])
            pal[i, k] = .7 * c + .3 * row_mean[i] if c is not row_mean[i] else c
            prev = pal[i, k]
    img = (np.clip(pal[::-1], 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)  # image row 0 = tip (UV v=1 in Blender)
    PAL.mkdir(parents=True, exist_ok=True)
    out = PAL / f'T_v2pal_{name}.png'
    Image.fromarray(img, 'RGB').save(out)
    return dict(name=name, file=out.relative_to(ROOT).as_posix(), sha256=sha(out), source=src.relative_to(ROOT).as_posix(),
                atlas_opaque_mean_lin=[round(float(x), 4) for x in lin[op].mean(0)], palette_mean_lin=[round(float(x), 4) for x in pal.reshape(-1, 3).mean(0)])


def top_view(npz, pals, flats, res=.003):
    """Nadir z-buffer of the triangles: coverage of the footprint disc and mean linear albedo of the visible surface."""
    d = np.load(npz); V, T, UV, S = d['V'], d['T'], d['UV'], d['S']
    lo, hi = V[:, :2].min(0), V[:, :2].max(0)
    nx, ny = int((hi[0] - lo[0]) / res) + 2, int((hi[1] - lo[1]) / res) + 2
    zb = np.full((ny, nx), -1e9, np.float32); col = np.zeros((ny, nx, 3), np.float32)
    P = (V[:, :2] - lo) / res
    for t in range(len(T)):
        p = P[T[t]]; z = V[T[t], 2]
        x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int) + 1
        gx, gy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        (ax, ay), (bx, by), (cx, cy) = p
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        l0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
        l1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
        l2 = 1 - l0 - l1
        inside = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        if not inside.any():
            continue
        zz = l0 * z[0] + l1 * z[1] + l2 * z[2]
        sub = zb[y0:y1, x0:x1]; win = inside & (zz > sub)
        if not win.any():
            continue
        uv = l0[..., None] * UV[t, 0] + l1[..., None] * UV[t, 1] + l2[..., None] * UV[t, 2]
        slot = int(S[t])
        if slot in pals:
            pal = pals[slot]
            iu = np.clip((uv[..., 0] * NPAL).astype(int), 0, NPAL - 1); iv = np.clip((uv[..., 1] * NV).astype(int), 0, NV - 1)
            c = pal[iv, iu]
        else:
            c = np.broadcast_to(np.asarray(flats.get(slot, (.3, .3, .2)), np.float32), uv.shape[:2] + (3,))
        sub[win] = zz[win]; col[y0:y1, x0:x1][win] = c[win]
    cov = zb > -1e8
    r = max(hi[0] - lo[0], hi[1] - lo[1]) / 2
    return dict(mean_lin=[round(float(x), 4) for x in col[cov].mean(0)], coverage_bbox=round(float(cov.mean()), 3),
                covered_m2=round(float(cov.sum() * res * res), 4), footprint_radius_m=round(float(r), 3))


def compose(records):
    panels = sorted({r['species'] for r in records})
    tw, th = 700, 392
    sheet = Image.new('RGB', (2 * tw, 70 + len(panels) * (th + 34)), 'white'); d = ImageDraw.Draw(sheet)
    d.text((12, 10), 'TruthTracks opaque vegetation v2 (Nanite Foliage geometry: no alpha) - close-up | 6 m field (Blender Cycles CPU)', fill='black', font=font(24))
    for i, sp in enumerate(panels):
        y = 70 + i * (th + 34)
        for j, k in enumerate(('closeup', 'field')):
            p = SHOTS / 'nfol_panels' / f'{sp}_{k}.png'
            if p.exists():
                sheet.paste(Image.open(p).convert('RGB').resize((tw, th), Image.LANCZOS), (j * tw, y))
        rs = [r for r in records if r['species'] == sp]
        d.text((8, y + th + 4), f"{sp}: {len(rs)} variants, {min(r['tris'] for r in rs)}-{max(r['tris'] for r in rs)} tris, h {max(r['height_m'] for r in rs):.2f} m", fill='black', font=font(20))
    out = SHOTS / 'nfol_opaque_v2_assets.png'; sheet.save(out, optimize=True)
    return out


def main():
    argv = sys.argv[1:]
    passthru = argv[argv.index('--') + 1:] if '--' in argv else []
    own = argv[:argv.index('--')] if '--' in argv else argv
    pals = [p for p in (palette(n, int(hashlib.sha256(n.encode()).hexdigest()[:8], 16)) for n in ATLASES) if p]
    (OUT / '_build').mkdir(parents=True, exist_ok=True)
    (OUT / '_build/palettes_v2.json').write_text(json.dumps(pals, indent=1), encoding='utf-8')
    print('palettes', len(pals))
    if '--palettes-only' in own:
        return
    if '--no-blender' not in own:
        log = ROOT / 'reports/benchmark/nfol_opaque_v2_blender.log'
        with open(log, 'w', encoding='utf-8') as fh:
            r = subprocess.run([str(BLENDER), '--factory-startup', '--background', '--disable-autoexec', '--python-exit-code', '1',
                                '--python', str(ROOT / 'tools/generate_veg_opaque_v2_blender.py'), '--'] + passthru, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        if r.returncode:
            raise SystemExit(f'Blender failed ({r.returncode}); see {log}')
    build = json.loads((OUT / '_build/opaque_v2_assets.json').read_text(encoding='utf-8'))
    pal_lin = {p['name']: (np.asarray(Image.open(ROOT / p['file']).convert('RGB'), np.float32) / 255) ** 2.2 for p in pals}
    pal_lin = {k: v[::-1] for k, v in pal_lin.items()}  # index 0 = base (matches top_view's iv from UV v)
    sys.path.insert(0, str(ROOT / 'tools'))
    for r in build['assets']:
        pals_i = {i: pal_lin[s] for i, s in enumerate(r['slots']) if s in pal_lin}
        r['flat_colors_lin'] = {**{'corn_Stalk': [.38, .50, .20], 'rice_Stem': [.48, .58, .25], 'wheat_Stem_ripe': [.80, .68, .40], 'wheat_Stem_green': [.45, .55, .25]},
                                **(r.get('flat_colors_lin') or {})}
        r['flat_colors_lin'] = {k: v for k, v in r['flat_colors_lin'].items() if 'flat:' + k in r['slots']}
        flats = {i: tuple(r['flat_colors_lin'][s[5:]]) for i, s in enumerate(r['slots']) if s.startswith('flat:')}
        for i, s in enumerate(r['slots']):  # textured opaque parts (palm bark): texture mean
            if s.startswith('tex:'):
                flats[i] = tuple(float(x) for x in ((np.asarray(Image.open(V1TEX / s[4:]).convert('RGB'), np.float32) / 255) ** 2.2).reshape(-1, 3).mean(0))
        r['top_view'] = top_view(ROOT / r['geometry'], pals_i, flats)
    blade_mean = {}
    for r in build['assets']:
        blade_mean.setdefault(r['species'], []).append(r['top_view']['mean_lin'])
    blade_mean = {k: [round(float(x), 4) for x in np.mean(v, 0)] for k, v in blade_mean.items()}
    cat = dict(schema='truthtracks.vegetation_opaque_catalog.v2', generated_utc=datetime.now(timezone.utc).isoformat(),
               generator=dict(geometry='tools/generate_veg_opaque_v2_blender.py', driver='tools/run_veg_opaque_v2.py', blender=build['blender'],
                              plans='tools/generate_grass_clumps_v1_blender.py, tools/generate_procedural_vegetation_v1_blender.py'),
               license='CC0-1.0: original procedural geometry; palettes derived from the CC0 v1 atlases (data/assets/vegetation_procedural_v1/textures).',
               conventions=dict(units='metres', up='+Z', pivot='base centre z=0', uv='u = palette entry, v = along the element (0 base, 1 tip)',
                                materials='opaque two-sided; slot "grass_<type>_Leaf|Panicle" or atlas name -> T_v2pal_<slot>; "flat:<key>" -> flat colour',
                                nanite='enable Nanite with ShapePreservation=Voxelize (Nanite Foliage)'),
               blade_mean_top_lin=blade_mean, palettes=pals, assets=build['assets'],
               canopy_factor=json.loads((OUT / '_build/canopy_factor_v2.json').read_text()) if (OUT / '_build/canopy_factor_v2.json').exists() else {},
               canopy_factor_note='closed-stand nadir brightness / bare ground (grey albedo, Cycles sun 45 deg + sky); --canopy-factor',
               stand_albedo=json.loads((OUT / '_build/stand_albedo_v2.json').read_text()) if (OUT / '_build/stand_albedo_v2.json').exists() else {},
               stand_albedo_note=('veg3: closed stand with its own palette colours at nadir (Cycles sun 45 deg + sky): A = blade aggregate / white '
                                  'ground, V = visible unshadowed ground share; instance colour for tint T = T (1 - V) / A; verify = rendered '
                                  'aggregate / tint at that colour; --stand-albedo'))
    (OUT / 'catalog_v2.json').write_text(json.dumps(cat, indent=1), encoding='utf-8')
    sheet = compose(build['assets'])
    print('assets', len(build['assets']), 'sheet', sheet)
    for k, v in blade_mean.items():
        print(' ', k, v)


if __name__ == '__main__':
    main()
