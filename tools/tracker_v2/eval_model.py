"""MIT. Full evaluation of a tracker_v2 checkpoint on a split (all 19 frames, tiled inference, fixed thresholds).

    python tools/tracker_v2/eval_model.py --ckpt <run>/best.pt --split val [--weights ema|raw] [--score 0.3] [--max-clips N]
Writes <run>/eval_<split>_<weights>.json and prints the three-step summary (evalv2).
"""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs as I  # noqa: E402
import train as TR  # noqa: E402  (before evalv2, which puts tracker_v1 on sys.path: tracker_v1 also has a train.py)
import evalv2 as EV  # noqa: E402
from model import P3v2  # noqa: E402


@torch.no_grad()
def detect_clip(model, cdir, dev, T=6, score_thr=0.3, decoder='centre'):
    ec = I.EasyClip(cdir)
    dets = [None] * ec.nf
    starts = list(range(0, ec.nf - T + 1, T))
    if starts[-1] + T < ec.nf:
        starts.append(ec.nf - T)
    for t0 in starts:
        fr = list(range(t0, t0 + T))
        need = [j for j, f in enumerate(fr) if dets[f] is None]
        if not need:
            continue
        out, _ = TR.infer_frames(model, cdir, fr, need, dev)
        for q, j in enumerate(need):
            dets[fr[j]] = TR.decode(out[q, 0], out[q, 1], ec, heat_thr=score_thr) if decoder == 'centre' else TR.decode_mask(out[q, 0], ec)
    return dets, ec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--root', default=str(WORK_ROOT / 'Dataset/ocean_easy_v1'))
    ap.add_argument('--split', default='val')
    ap.add_argument('--weights', default='ema', choices=['ema', 'raw'])
    ap.add_argument('--score', type=float, default=0.3)
    ap.add_argument('--max-clips', type=int, default=0)
    ap.add_argument('--decoder', default='mask', choices=['centre', 'mask'])
    a = ap.parse_args()
    dev = 'cuda'
    ck = torch.load(a.ckpt, map_location=dev)
    I.set_input_set(ck.get('inputs', 'base'))
    import model as _M; _M.set_arch(ck.get('arch', 'P3'))
    model = P3v2(I.GROUP_SLICES).to(dev)
    model.load_state_dict(ck['model'] if a.weights == 'ema' else ck['model_raw'])
    model.stem.off = set(ck.get('off', []))
    model.eval()
    clips = TR.clip_list(a.root, a.split)
    if a.max_clips:
        clips = clips[:a.max_clips]
    res = {}
    t0 = time.time()
    for i, c in enumerate(clips):
        dets, ec = detect_clip(model, c, dev, score_thr=a.score, decoder=a.decoder)
        res[c.name] = EV.evaluate_clip(c, dets, score_thr=a.score, track=True, grid=(ec.x0, ec.y0, ec.pix, ec.n, ec.n))
        if i % 10 == 0:
            print('  %d / %d clips, %.0f s' % (i + 1, len(clips), time.time() - t0), flush=True)
    s = EV.summarise(res)
    EV.print_summary(s, '%s (%s weights, step %s, %s decoder) on %s: %d clips, score >= %.2f' % (Path(a.ckpt).name, a.weights, ck.get('step'), a.decoder, a.split, len(clips), a.score))
    out = Path(a.ckpt).parent / ('eval_%s_%s_%s_%s.json' % (Path(a.ckpt).stem, a.split, a.weights, a.decoder))
    out.write_text(json.dumps(dict(summary=s, per_clip={k: {kk: vv for kk, vv in v.items() if kk != 'rows'} for k, v in res.items()},
                                   rows=[dict(r, clip=k) for k, v in res.items() for r in v['rows']]), default=float))
    print('written', out)


if __name__ == '__main__':
    main()
