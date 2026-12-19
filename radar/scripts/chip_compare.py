"""Old vs new MBP chip (time taper vs aspect weights) at given frames, on the complex images: peak dB and sharpness.

    python chip_compare.py WORK SCENE MOVERS ID[,ID...] FRAME[,FRAME...] OUT_DIR [--mbp-classes ...]

WORK is a run_videosar work dir with synth done (sig.npy, head.cphd, synth.json). Builds the chips exactly as
run_videosar.make_targets does, forms each listed frame twice (aspect weights off / on, same pulses, same grid),
writes <id>_f<k>.png (old | new, one shared dB scale per pair) and prints one JSON line per chip and frame.
"""
import dataclasses
import json
import os
import sys
import types

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_videosar as rv                         # noqa: E402
from rfecho import cphd_io as cio, movers as mvs, scene as scn, videosar as vs   # noqa: E402

work, scene, movers, ids, frames, out = sys.argv[1:7]
ids, frames = ids.split(','), [int(x) for x in frames.split(',')]
os.makedirs(out, exist_ok=True)
sc = scn.load_scene_pack(scene)
M, _ = mvs.load_movers(movers, seed=0)
info = json.load(open(os.path.join(work, 'synth.json')))
colf = cio.load_collect(os.path.join(work, 'head.cphd'))
sig = np.load(os.path.join(work, 'sig.npy'), mmap_mode='r')
geo = vs.Geometry.from_collect(colf)
plan = vs.plan_frames(geo, cpi_s=1.5, step_s=0.1)
res = []
for flag in (True, False):                         # no_aspect_weights True = old, False = new
    a = types.SimpleNamespace(extent=200.0, center_pack=False, spacing=0.5, no_mbp=False, mbp_classes='', max_chips=10 ** 6,
                              chip_min_spacing=0.1, chip_surface=False, no_aspect_weights=flag)
    keep_ids = set(ids)
    Msel = M
    tg = [t for t in rv.make_targets(a, sc, Msel, colf, geo, info)[1:] if str(t[3]['id']) in keep_ids]
    for k in frames:
        p = dataclasses.replace(plan, starts=plan.starts[k:k + 1], t_center=plan.t_center[k:k + 1])
        imgs = {}
        vs.videosar_multi(sig, geo, p, [(n, g, x, m['aspect']) for n, g, x, m in tg],
                          lambda name, kk, t, img: imgs.__setitem__(name, img), progress=False)
        for n, _, _, m in tg:
            I = np.abs(imgs[n].reshape(m['shape'])).astype(np.float64)
            res.append(dict(id=str(m['id']), frame=k, t=round(float(plan.t_center[k]), 2), mode='old' if flag else 'new',
                            peak_db=round(float(20 * np.log10(I.max() + 1e-30)), 2), sharpness=float(vs.sharpness(I)), img=I))
for i in ids:
    for k in frames:
        o = next(r for r in res if r['id'] == i and r['frame'] == k and r['mode'] == 'old')
        n = next(r for r in res if r['id'] == i and r['frame'] == k and r['mode'] == 'new')
        hi = max(o['peak_db'], n['peak_db'])
        tiles = [np.clip((20 * np.log10(r['img'] + 1e-30) - (hi - 40)) / 40 * 255, 0, 255).astype(np.uint8) for r in (o, n)]
        sep = np.full((tiles[0].shape[0], 6), 255, np.uint8)
        Image.fromarray(np.hstack([tiles[0], sep, tiles[1]])).save(os.path.join(out, f'{i}_f{k:04d}.png'))
        print(json.dumps(dict(id=i, frame=k, t=o['t'], peak_db_old=o['peak_db'], peak_db_new=n['peak_db'],
                              sharpness_old=round(o['sharpness'], 6), sharpness_new=round(n['sharpness'], 6),
                              sharpness_gain=round(n['sharpness'] / max(o['sharpness'], 1e-30), 2))), flush=True)
