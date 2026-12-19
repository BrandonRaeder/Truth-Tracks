"""MIT. Score a tracker_v2 checkpoint and / or the classical baseline on a split of the realistic set (evalv3: ignore ships,
5 size classes, speed and noise bands). The model is scored with the raw mask decoder and with a frozen decode-rule file.

    python eval_real.py --root $TT_WORK_ROOT/Dataset/ocean_real_v1 --split pilot --ckpt <run>/last.pt --rules <decode_rules.json> --baseline --out <dir>
Network outputs are cached (cache_preds.py) under <out>/pred_cache.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inputs as I  # noqa: E402
import train as TR  # noqa: E402
import decode_tune as DT  # noqa: E402  (routes the tracker's minimum track length through DT._min_hits)
import evalv3 as E3  # noqa: E402


def score(clips, dets_fn, min_hits, score_thr):
    res = {}
    DT._min_hits[0] = min_hits
    for c in clips:
        ec = I.EasyClip(c)
        res[c.name] = E3.evaluate_clip(c, dets_fn(c, ec), score_thr=score_thr, track=True, grid=(ec.x0, ec.y0, ec.pix, ec.n, ec.n), min_hits=min_hits)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--rules', default=None)
    ap.add_argument('--baseline', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = TR.clip_list(a.root, a.split)
    report = {}
    if a.baseline:
        import baseline as BL
        t0 = time.time()
        res = score(clips, lambda c, ec: BL.detect_clip(c, 'dpca', 'cuda'), 2, 0.5)
        s, rows = E3.summarise(res)
        E3.print_summary(s, 'classical baseline (dpca, score >= 0.5) on %s: %d clips (%.0f s)' % (a.split, len(clips), time.time() - t0))
        report['baseline'] = dict(summary=s, rows=rows)
    if a.ckpt:
        tag = '%s_%s' % (Path(a.ckpt).parent.name, Path(a.ckpt).stem)
        cache = out / 'pred_cache'
        r = subprocess.run([sys.executable, '-W', 'ignore', str(HERE / 'cache_preds.py'), '--ckpt', a.ckpt, '--root', a.root, '--split', a.split, '--out', str(cache)],
                           cwd=str(HERE), capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit('cache_preds failed:\n' + r.stdout[-2000:] + r.stderr[-2000:])
        rule_sets = [('raw mask decoder', DT.RAW)]
        if a.rules:
            rule_sets.append(('frozen rules', json.loads(Path(a.rules).read_text())['rules']))
        for name, rl in rule_sets:
            def dets_fn(c, ec, rl=rl):
                z = np.load(cache / tag / a.split / (c.name + '.npz'))
                return [[d for d in DT.blobs(z['mask'][k], z['heat'][k], ec, rl['close_px']) if d['npx'] >= rl['min_px'] and d['heat'] >= rl['heat_min']] for k in range(ec.nf)]
            res = score(clips, dets_fn, rl['min_hits'], DT.SCORE)
            s, rows = E3.summarise(res)
            E3.print_summary(s, '%s, %s %s on %s: %d clips' % (tag, name, DT.key(rl), a.split, len(clips)))
            report['%s|%s' % (tag, name)] = dict(summary=s, rows=rows, rules=rl,
                                                per_clip={k: {kk: vv for kk, vv in v.items() if kk != 'rows'} for k, v in res.items()})
    (out / ('eval_real_%s.json' % a.split)).write_text(json.dumps(report, default=float))
    print('written', out / ('eval_real_%s.json' % a.split))


if __name__ == '__main__':
    main()
