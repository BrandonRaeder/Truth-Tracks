"""MIT. veg3 per-type grass stand calibration measured in the renderer that has to match the imagery (UE, nadir 120 m).

For every opaque v2 grass type the stand aggregate is linear in the per-instance colour c (custom data 0..2):
    S = G + p (a c E + v G - G)     per channel, E = G / T (ground radiance per unit albedo at the patch)
with a = blade aggregate albedo per unit c (top-view albedo x darkening, both as UE renders them at altitude) and
v = visible ground share. Two renders of the same Konza patch with uniform c = C1 and C2 (positions, scales, lattice and
presence unchanged; only the grass type is swapped) plus one render without clumps give a and v per type; the instance
colour that makes the aggregate equal the local ground tint T is then c = T (1 - v) / a (tools/grass_stand_v3.py).
The Cycles stand model (catalog stand_albedo, --stand-albedo) stays as the physical reference; this measures the
renderer (VSM / Lumen cannot resolve blade-scale shadowing at altitude).

  prepare           write calibration scenes data/scenes_veg3cal/<type>_<k>/demo_konza_classes_v3.json (+ ground-only)
  render            (inside ue_lock) ff_consistency nadir120 for every calibration scene
  fit               measure -> data/assets/vegetation_opaque_v2/stand_ue_v3.json
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
BASE = 'demo_konza'
VIEWS = ROOT / 'reports/benchmark/nfol_views_v1.json'
CAL = ROOT / 'data/scenes_veg3cal'
OUT = ROOT / 'data/assets/vegetation_opaque_v2/stand_ue_v3.json'
C1, C2 = .5, 1.5
PY = ROOT / '.venv/Scripts/python.exe'


def types():
    import veg_canopy_v1 as vc
    return list(vc.GRASS_LOD)


def prepare():
    import prepare_crop_scatter_v1 as pc
    src = ROOT / f'data/scenes/{BASE}_classes_v3.json'
    ground = CAL / 'ground'; ground.mkdir(parents=True, exist_ok=True)
    d = json.loads(src.read_text(encoding='utf-8'))
    d['crop_scatter_v1']['groups'] = [g for g in d['crop_scatter_v1']['groups'] if not g['species'].startswith('grass_')]
    (ground / f'{BASE}_classes_v3.json').write_text(json.dumps(d, separators=(',', ':')), encoding='utf-8')
    for t in types():
        for k, c in (('c1', C1), ('c2', C2)):
            dst = CAL / f'{t}_{k}'; dst.mkdir(parents=True, exist_ok=True)
            p = dst / f'{BASE}_classes_v3.json'; p.write_bytes(src.read_bytes())
            pc.grass_type = lambda *a, _t=t: _t
            pc.prepare(p)
            s = json.loads(p.read_text(encoding='utf-8'))
            for g in s['crop_scatter_v1']['groups']:
                if not g['species'].startswith('grass_'):
                    continue
                a = np.fromfile(ROOT / g['file'], '<f4').reshape(-1, g['stride']).copy()
                a[:, 4:7] = c
                blob = a.astype('<f4').tobytes(); sha = hashlib.sha256(blob).hexdigest()
                f = ROOT / 'data/scatter/crop_scatter_v1' / f'veg3cal_{t}_{k}_{sha[:12]}.bin'; f.write_bytes(blob)
                g['file'] = f.relative_to(ROOT).as_posix(); g['sha256'] = sha
            p.write_text(json.dumps(s, separators=(',', ':')), encoding='utf-8')
            print('prepared', t, k, flush=True)


def render():
    env = dict(os.environ, FF_IN_LOCK='1')
    runs = [('veg3cal_ground', CAL / 'ground')] + [(f'veg3cal_{t}_{k}', CAL / f'{t}_{k}') for t in types() for k in ('c1', 'c2')]
    for label, d in runs:
        subprocess.run([str(PY), str(ROOT / 'tools/ff_consistency.py'), 'render', str(VIEWS), label, '--scene-directory', str(d), '--only', BASE,
                        '--views-only', 'nadir120'], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print('rendered', label, flush=True)


def fit():
    import ff_consistency as ff
    case = next(c for c in json.loads(VIEWS.read_text())['cases'] if c['scene'] == BASE)
    rel, ok = ff.ground_map(case, 'nadir120')

    def disc(label):
        img = np.asarray(Image.open(ff.frame_path(label, BASE, 'nadir120')).convert('RGB'), np.float64) / 255
        return (img[ok] ** 2.2).mean(0)
    G = disc('veg3cal_ground')
    scene = json.loads((CAL / 'ground' / f'{BASE}_classes_v3.json').read_text(encoding='utf-8'))
    key = scene['ground_materials']['surface_classes_v3']; ext = key['extent_m']
    tint = (np.asarray(Image.open(ROOT / key['tint']['file']).convert('RGB'), np.float64) / 255) ** 2.2
    th, tw = tint.shape[:2]; te, tn = case['target'][:2]
    yy, xx = np.mgrid[0:th, 0:tw]
    e = ext['west_m'] + (xx + .5) / tw * (ext['east_m'] - ext['west_m']); n = ext['north_m'] - (yy + .5) / th * (ext['north_m'] - ext['south_m'])
    T = tint[np.hypot(e - te, n - tn) < ff.R_DISC].mean(0)
    E = G / T
    import re
    upblend = float(re.search(r"TT_BLADE_UPBLEND', '([0-9.]+)'", (ROOT / 'tools/import_veg_opaque_v2.py').read_text()).group(1))
    out = dict(schema='truthtracks.grass_stand_ue.v3', base_scene=BASE, blade_upblend_at_measurement=upblend, view='nadir120 (ff_consistency disc R=%g m)' % ff.R_DISC, c1=C1, c2=C2,
               ground_radiance=np.round(G, 5).tolist(), ground_tint=np.round(T, 5).tolist(), types={})
    import veg_canopy_v1 as vc
    for t in types():
        s = json.loads((CAL / f'{t}_c1' / f'{BASE}_classes_v3.json').read_text(encoding='utf-8'))
        cnt = 0
        for g in s['crop_scatter_v1']['groups']:
            if g['species'].startswith('grass_'):
                a = np.fromfile(ROOT / g['file'], '<f4').reshape(-1, g['stride'])
                cnt += int((np.hypot(a[:, 0] - te, a[:, 1] - tn) < ff.R_DISC).sum())
        p = min(1., cnt / (np.pi * ff.R_DISC ** 2 / vc.GRASS_LOD[t]['spacing'] ** 2))
        S1, S2 = disc(f'veg3cal_{t}_c1'), disc(f'veg3cal_{t}_c2')
        a = (S2 - S1) / (p * (C2 - C1) * E)
        v = float(np.mean(((S1 - G) / p + G - a * C1 * E) / G))
        out['types']['grass_' + t] = dict(A=np.round(a, 6).tolist(), V=round(v, 5), presence=round(p, 3), S1=np.round(S1, 5).tolist(), S2=np.round(S2, 5).tolist())
        print(t, out['types']['grass_' + t], flush=True)
    OUT.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    {'prepare': prepare, 'render': render, 'fit': fit}[sys.argv[1]]()
