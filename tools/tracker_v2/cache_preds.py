"""MIT. Cache the network outputs of a tracker_v2 checkpoint for a split, so decoders can be compared on CPU without re-running the net.

    python tools/tracker_v2/cache_preds.py --ckpt <run>/last.pt --split val [--out $TT_WORK_ROOT/Runs/easy_dual_v1/pred_cache]
Writes <out>/<run>_<ckpt stem>/<split>/<clip>.npz with mask, heat, size as uint8 (probability x 255), shape [19, n, n].
Same tiled inference as eval_model.py (EMA weights). Finished clips are skipped.
"""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs as I  # noqa: E402
import train as TR  # noqa: E402
from model import P3v2  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--root', default=str(WORK_ROOT / 'Dataset/ocean_easy_v1'))
    ap.add_argument('--split', default='val')
    ap.add_argument('--out', default=str(WORK_ROOT / 'Runs/easy_dual_v1/pred_cache'))
    ap.add_argument('--T', type=int, default=6)
    a = ap.parse_args()
    dev = 'cuda'
    ck = torch.load(a.ckpt, map_location=dev)
    I.set_input_set(ck.get('inputs', 'base'))
    import model as _M; _M.set_arch(ck.get('arch', 'P3'))
    model = P3v2(I.GROUP_SLICES).to(dev)
    model.load_state_dict(ck['model'])
    model.stem.off = set(ck.get('off', []))
    model.eval()
    dst = Path(a.out) / ('%s_%s' % (Path(a.ckpt).parent.name, Path(a.ckpt).stem)) / a.split
    dst.mkdir(parents=True, exist_ok=True)
    clips = TR.clip_list(a.root, a.split)
    t0 = time.time()
    for i, c in enumerate(clips):
        f = dst / (c.name + '.npz')
        if f.is_file():
            continue
        ec = I.EasyClip(c)
        T = a.T
        arr = np.zeros((ec.nf, 3, ec.n, ec.n), np.uint8)
        have = [False] * ec.nf
        starts = list(range(0, ec.nf - T + 1, T))
        if starts[-1] + T < ec.nf:
            starts.append(ec.nf - T)
        for s0 in starts:
            fr = list(range(s0, s0 + T))
            need = [j for j, k in enumerate(fr) if not have[k]]
            if not need:
                continue
            out, _ = TR.infer_frames(model, c, fr, need, dev)
            q8 = (out.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
            for q, j in enumerate(need):
                arr[fr[j]] = q8[q]
                have[fr[j]] = True
        tmp = dst / (c.name + '.tmp.npz')
        np.savez_compressed(tmp, mask=arr[:, 0], heat=arr[:, 1], size=arr[:, 2], step=int(ck.get('step') or -1))
        tmp.replace(f)
        print('%s %d / %d %s  %.0f s' % (time.strftime('%H:%M:%S'), i + 1, len(clips), c.name, time.time() - t0), flush=True)
    print('cache done', dst, flush=True)


if __name__ == '__main__':
    main()
