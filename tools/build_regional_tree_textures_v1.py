"""Build derived textures for regional trees v1 (cypress, stone pine, eucalyptus) from CC0 sources.

Inputs : data/assets/vegetation_regional_v1/_sources/* (tools/fetch_regional_tree_textures_v1.py)
         data/assets/vegetation_procedural_v1/_sources/ambientcg_LeafSet013 (v1 source, read only)
Outputs: data/assets/vegetation_regional_v1/textures/T_*.png|jpg + textures_regional_v1.json

Reuses the card / sprite / normal-map code of tools/build_vegetation_textures_v1.py (imported as a module with its
output paths redirected; v1 outputs are not touched):
  * T_cypress_LeafCard    - ambientCG LeafSet019 conifer sprays on a twig, tinted to Cupressus sempervirens dark green
  * T_eucalyptus_LeafCard - ambientCG LeafSet013 lanceolate leaves, hanging along a reddish twig, tinted grey-green
  * T_stone_pine_LeafCard - procedural (numpy / PIL strokes): Pinus pinea needle tufts (paired 10-18 cm needles in
                            brush-like clusters at the twig tips), no source image
  * T_<species>_Bark      - Poly Haven bark scans copied unchanged (bark_bluegum, pine_bark, chinese_cedar_bark)
Usage: .venv\\Scripts\\python.exe tools\\build_regional_tree_textures_v1.py
"""
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import build_vegetation_textures_v1 as bt  # noqa: E402

BASE = ROOT / 'data/assets/vegetation_regional_v1'
SRC = BASE / '_sources'
SRC_V1 = ROOT / 'data/assets/vegetation_procedural_v1/_sources'
OUT = BASE / 'textures'
GENERATOR = 'tools/build_regional_tree_textures_v1.py'


def src_dir(aid):
    hits = list(SRC.glob(f'*_{aid}')) + list(SRC_V1.glob(f'*_{aid}'))
    assert hits, aid
    return hits[0]


# redirect the v1 module (module globals are looked up at call time)
bt.OUT, bt.SRC, bt.GENERATOR, bt.src_dir = OUT, SRC, GENERATOR, src_dir

LEAF_CARDS = {
    'cypress': dict(atlas='LeafSet019', leaf=0.17, card=0.45, count=34, twig=(.30, .22, .16),
                    tint=dict(sat=.78, gain=.50, mul=(.80, 1.0, .70)), ang=(15, 45), style='straight'),
    'eucalyptus': dict(atlas='LeafSet013', leaf=0.15, card=0.55, count=36, twig=(.46, .30, .22),
                       tint=dict(sat=.40, gain=.82, mul=(.92, 1.0, .95), add=(.04, .05, .05)), ang=(8, 28), style='weeping'),
}
BARKS = {'cypress': 'chinese_cedar_bark', 'stone_pine': 'pine_bark', 'eucalyptus': 'bark_bluegum'}


def build_pine_tuft_card(seed=401, size=1024, card_m=0.60):
    """Procedural Pinus pinea twig card: twig base at bottom centre; 4-6 needle tufts (fascicles of 2 needles,
    10-18 cm, radiating forward/sideways from the shoot tips). Drawn 2x supersampled."""
    rng = np.random.default_rng(seed)
    S = size * 2
    ppm = S / card_m
    col = Image.new('RGB', (S, S), (0, 0, 0)); dc = ImageDraw.Draw(col)
    alpha = Image.new('L', (S, S), 0); da = ImageDraw.Draw(alpha)
    hgt = Image.new('L', (S, S), 0); dh = ImageDraw.Draw(hgt)
    # twig skeleton: main shoot + 2-4 side shoots (y down image coords)
    bx, by = S / 2, S - 2
    shoots = []
    main_len = .40 * ppm
    ang = math.radians(90 + rng.uniform(-6, 6))
    shoots.append(((bx, by), (bx + math.cos(ang) * main_len, by - math.sin(ang) * main_len), .007 * ppm))
    for k in range(int(rng.integers(3, 5))):
        t = rng.uniform(.35, .75)
        sx, sy = bx + (shoots[0][1][0] - bx) * t, by + (shoots[0][1][1] - by) * t
        side = 1 if k % 2 == 0 else -1
        a = math.radians(90 - side * rng.uniform(35, 60))
        ln = rng.uniform(.14, .22) * ppm
        shoots.append(((sx, sy), (sx + math.cos(a) * ln, sy - math.sin(a) * ln), .005 * ppm))
    twig_c = (92, 70, 52)
    for (p, q, w) in shoots:
        dc.line([p, q], fill=twig_c, width=int(w)); da.line([p, q], fill=255, width=int(w)); dh.line([p, q], fill=200, width=int(w))
    # needle tufts at shoot tips (+ a few along the main shoot)
    tufts = [(q, math.atan2(-(q[1] - p[1]), q[0] - p[0]), 1.0) for p, q, w in shoots]
    for t in (.55, .8):
        p, q, w = shoots[0]
        tufts.append(((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t), math.atan2(-(q[1] - p[1]), q[0] - p[0]), .7))
    needles = []
    for (cx, cy), dirn, scale in tufts:
        for k in range(int(170 * scale)):
            # fascicle base slightly behind the tip, along the shoot
            back = rng.uniform(0, .07) * ppm
            x0, y0 = cx - math.cos(dirn) * back, cy + math.sin(dirn) * back
            spread = rng.normal(0, .95)
            a = dirn + float(np.clip(spread, -2.3, 2.3))
            ln = rng.uniform(.10, .18) * ppm * (1 - .35 * abs(spread) / 2.3)
            bend = rng.uniform(-.25, .25)
            pts = []
            for s in np.linspace(0, 1, 6):
                aa = a + bend * s
                pts.append((x0 + math.cos(aa) * ln * s, y0 - math.sin(aa) * ln * s))
            g = rng.uniform(.75, 1.15)
            base_c = np.array([58, 86, 40]) * g
            tip_c = np.array([82, 108, 52]) * g
            needles.append((pts, base_c, tip_c, rng.uniform(.0012, .0018) * ppm))
    order = rng.permutation(len(needles))
    for i in order:
        pts, c0, c1, w = needles[i]
        for j in range(len(pts) - 1):
            c = tuple(int(v) for v in np.clip(c0 + (c1 - c0) * j / (len(pts) - 2), 0, 255))
            dc.line([pts[j], pts[j + 1]], fill=c, width=max(2, int(round(w))))
            da.line([pts[j], pts[j + 1]], fill=255, width=max(2, int(round(w))))
            dh.line([pts[j], pts[j + 1]], fill=int(150 + 100 * rng.random()), width=max(2, int(round(w))))
    rgb = np.asarray(col.resize((size, size), Image.LANCZOS)).astype(np.float32) / 255
    a = np.asarray(alpha.resize((size, size), Image.LANCZOS)).astype(np.float32) / 255
    a = np.clip((a - .15) / .6, 0, 1)  # thin needles: keep coverage after the 2x downsample
    rgb = rgb / np.maximum(np.asarray(alpha.resize((size, size), Image.LANCZOS)).astype(np.float32)[..., None] / 255, .05)
    rgb = np.clip(rgb, 0, 1)
    h = ndimage.gaussian_filter(np.asarray(hgt.resize((size, size), Image.LANCZOS)).astype(np.float32) / 255, .8)
    n = bt.height_to_normal(h, 3.0)
    rgb = bt.edge_pad(rgb, a)
    stem = 'T_stone_pine_LeafCard'
    p = OUT / f'{stem}_BaseColor.png'
    bt.save_rgba(p, rgb, a)
    bt.record(stem, [p] + bt.save_normals(stem, n), [], {'seed': seed, 'size_px': size, 'card_m': card_m, 'tufts': len(tufts),
              'needles': len(needles), 'needle_length_m': [.10, .18], 'method': 'procedural PIL strokes (2x supersampled), no source image',
              'card_origin': 'twig base at bottom centre (u=0.5, v=0)'}, 'leaf_cluster_card')
    return float(a.mean())


def copy_barks():
    prov = json.loads((SRC / 'provenance_regional_v1.json').read_text(encoding='utf-8'))
    dims = {a['id']: a.get('dimensions_mm') for a in prov['assets']}
    for sp, aid in BARKS.items():
        files = []
        for m, tag in (('albedo', 'BaseColor'), ('normal_gl', 'Normal_GL'), ('normal_dx', 'Normal_DX'), ('roughness', 'Roughness')):
            dst = OUT / f'T_{sp}_Bark_{tag}.jpg'
            shutil.copyfile(src_dir(aid) / f'{m}_2k.jpg', dst)
            files.append(dst)
        bt.record(f'T_{sp}_Bark', files, [f'polyhaven:{aid}'],
                  {'tile_m': [round(d / 1000, 3) for d in dims[aid]] if dims.get(aid) else None, 'copied_unchanged': True}, 'bark_tile')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    copy_barks()
    for i, (sp, cfg) in enumerate(LEAF_CARDS.items()):
        cov = bt.build_leaf_card(sp, cfg, seed=300 + i)
        print(sp, 'leaf card coverage', round(cov, 3))
    print('stone_pine leaf card coverage', round(build_pine_tuft_card(), 3))
    man = {'schema': 'truthtracks.vegetation_textures.v1', 'generated_utc': datetime.now(timezone.utc).isoformat(),
           'generator': GENERATOR, 'source_provenance': (SRC / 'provenance_regional_v1.json').relative_to(ROOT).as_posix(),
           'normal_convention': 'both *_Normal_GL (OpenGL, Blender) and *_Normal_DX (DirectX, Unreal) provided',
           'alpha': 'leaf card BaseColor PNGs carry the opacity mask in A; colour is edge-padded under alpha',
           'textures': bt.records}
    (OUT / 'textures_regional_v1.json').write_text(json.dumps(man, indent=2), encoding='utf-8')
    print('textures:', len(bt.records))


if __name__ == '__main__':
    main()
