"""tracker_v3 full-split evaluation (100% apples-to-apples evalv3 metrics) + prediction caching.

Caches [19, 8, 2000, 2000] fp16/uint8 predictions per clip (mask, heat, off_e, off_n, ve, vn, lve, lvn) so we can:
 1. Evaluate raw mask decoder (mask_thr=0.5, min_px=8, min_hits=2, zero post-hoc tuning!)
 2. Evaluate unified physics decoder (offset centre refinement + learned velocity into IMM/RTS tracker!)
 3. Optionally tune lightweight decode thresholds strictly on `val` (using evalv3, NOT evalv2!)
 4. Generate side-by-side visual comparisons against Claude's best model.
"""
from __future__ import annotations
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

HERE = Path(__file__).resolve().parent
REPO_TOOLS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_TOOLS / 'tracker_v2'))

import inputs_v3 as I3  # noqa: E402
import decode_v3 as D3  # noqa: E402
import train_v3 as T3  # noqa: E402
from model_v3 import build_model  # noqa: E402
import evalv3 as E3  # noqa: E402
import decode_tune as DT  # noqa: E402


@torch.no_grad()
def predict_clip_all_frames(model, cdir: Path, dev: str, T: int = 10, tile: int = 640,
                            reloc_wins: tuple[int, int, int] = I3.RELOC_WINS, tta: bool = False):
    """Run overlapping T-frame windows (or 1 single pass when T >= nf!) to predict all 19 frames cleanly."""
    ec = I3.SarClip(cdir)
    nf = ec.nf
    # Cover [0..nf-1] cleanly with overlapping windows so boundary frames have context
    if T >= nf:
        windows = [(0, list(range(nf)))]
    else:
        stride = max(1, T - 3)
        starts = list(range(0, nf - T + 1, stride))
        if starts[-1] + T < nf:
            starts.append(nf - T)
        windows = [(s0, list(range(s0, s0 + T))) for s0 in starts]

    acc = np.zeros((nf, 8, ec.n, ec.n), dtype=np.float32)
    cnt = np.zeros((nf, 1, 1, 1), dtype=np.float32)
    for s0, fr in windows:
        # Weight interior frames higher than window edge frames when overlapping
        out, _ = T3.infer_frames_v3(model, cdir, fr, list(range(len(fr))), dev, tile=tile, reloc_wins=reloc_wins, tta=tta)
        onp = out.cpu().numpy()
        for j, f in enumerate(fr):
            # Edge frames get weight 0.5 unless they are clip boundaries
            w = 1.0 if (0 < j < len(fr) - 1 or f == 0 or f == nf - 1) else 0.5
            acc[f] += onp[j] * w
            cnt[f] += w
    return acc / np.maximum(cnt, 1e-6), ec


def eval_split(ckpt_path: str | Path, root: str | Path, split: str, out_dir: str | Path,
               T_override: int = 0, rules_path: str | None = None, save_cache: bool = True, tta: bool = False):
    dev = 'cuda'
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    arch = ck['arch']
    T = T_override if T_override > 0 else int(ck.get('frames', 10))
    tile = int(ck.get('crop', 640))
    reloc_wins = tuple(ck.get('reloc_wins', (7, 25, 65)))
    model = build_model(arch, I3.GROUP_SLICES, chunk=min(5, T)).to(dev)
    model.load_state_dict(ck['model'])
    model.eval()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / 'pred_cache' / split
    if save_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)

    clips = T3.clip_list(root, split)
    t0 = time.time()
    print(f"Evaluating {Path(ckpt_path).parent.name}/{Path(ckpt_path).name} ({arch}, step={ck.get('step')}, T={T}, tile={tile}, reloc={reloc_wins}, tta={tta}) on {split} ({len(clips)} clips)...", flush=True)

    # First pass: infer & cache (compact: mask/heat uint8, off/vel/lv float16 ONLY on mask >= 0.25 or full uint8/f16)
    # Wait: storing full [19, 2, 2000, 2000] uint8 mask+heat takes only ~8 MB compressed per clip!
    # We evaluate directly from in-memory fp32 predictions AND save mask+heat uint8 + per-frame decoded dicts for instant re-decoding!
    configs = [
        ('raw_mask_no_vel', dict(mask_thr=0.5, peak_thr=0.0, rel_thr=0.0, min_px=8, close_px=0, heat_min=0.0, use_offset=False, use_vel=False, min_hits=2, pos_sd=10.0)),
        ('unified_clean', dict(mask_thr=0.5, peak_thr=0.0, rel_thr=0.0, min_px=10, close_px=0, heat_min=0.08, use_offset=True, use_vel=True, min_hits=5, pos_sd=8.0)),
        ('hysteresis_no_vel', dict(mask_thr=0.25, peak_thr=0.40, rel_thr=0.55, min_px=10, close_px=0, heat_min=0.08, use_offset=True, use_vel=False, min_hits=6, pos_sd=8.0)),
        ('hysteresis_unified', dict(mask_thr=0.25, peak_thr=0.40, rel_thr=0.55, min_px=10, close_px=0, heat_min=0.08, use_offset=True, use_vel=True, min_hits=6, pos_sd=8.0)),
    ]
    if rules_path and Path(rules_path).is_file():
        r_cfg = json.loads(Path(rules_path).read_text())['rules']
        configs.append(('frozen_rules', r_cfg))

    results = {name: {} for name, _ in configs}
    raw_blobs_all = {}

    for i, c in enumerate(clips):
        npz_path = cache_dir / f'{c.name}.npz'
        pred, ec = predict_clip_all_frames(model, c, dev, T=T, tile=tile, reloc_wins=reloc_wins, tta=tta)
        if save_cache:
            m8 = np.clip(np.round(pred[:, 0] * 255.0), 0, 255).astype(np.uint8)
            h8 = np.clip(np.round(pred[:, 1] * 255.0), 0, 255).astype(np.uint8)
            np.savez_compressed(npz_path, mask=m8, heat=h8, step=int(ck.get('step') or -1))
        # Also save pre-extracted loose candidate blobs (mask>=0.4) with offset+vel for fast val decode tuning!
        cand_frames = [
            D3.decode_frame(
                pred[k, 0], pred[k, 1], ec,
                off_e=pred[k, 2], off_n=pred[k, 3],
                ve_map=pred[k, 4], vn_map=pred[k, 5],
                lve_map=pred[k, 6], lvn_map=pred[k, 7],
                mask_thr=0.45, min_px=6, close_px=0, heat_min=0.0, use_offset=True, use_vel=True, pos_sd=8.0,
            )
            for k in range(ec.nf)
        ]
        # Strip mask arrays from JSON summary of candidates
        raw_blobs_all[c.name] = [
            [{kk: vv for kk, vv in d.items() if kk != 'mask'} for d in fr]
            for fr in cand_frames
        ]

        grid = (ec.x0, ec.y0, ec.pix, ec.n, ec.n)
        for name, cfg in configs:
            dets = [
                D3.decode_frame(
                    pred[k, 0], pred[k, 1], ec,
                    off_e=pred[k, 2], off_n=pred[k, 3],
                    ve_map=pred[k, 4], vn_map=pred[k, 5],
                    lve_map=pred[k, 6], lvn_map=pred[k, 7],
                    mask_thr=cfg['mask_thr'], peak_thr=cfg.get('peak_thr', 0.0), rel_thr=cfg.get('rel_thr', 0.0),
                    min_px=cfg['min_px'], close_px=cfg['close_px'],
                    heat_min=cfg['heat_min'], use_offset=cfg['use_offset'], use_vel=cfg['use_vel'],
                    pos_sd=cfg.get('pos_sd', 8.0),
                )
                for k in range(ec.nf)
            ]
            DT._min_hits[0] = cfg['min_hits']
            results[name][c.name] = E3.evaluate_clip(c, dets, score_thr=0.3, track=True, grid=grid, min_hits=cfg['min_hits'])
        if (i + 1) % 8 == 0 or (i + 1) == len(clips):
            print(f"  {i+1:3d}/{len(clips)} clips ({time.time()-t0:.0f}s)", flush=True)

    report = {}
    for name, cfg in configs:
        s, rows = E3.summarise(results[name])
        E3.print_summary(s, f"{Path(ckpt_path).parent.name} [{name}] on {split}: {len(clips)} clips")
        report[name] = dict(
            rules=cfg, summary=s, rows=rows,
            per_clip={k: {kk: vv for kk, vv in v.items() if kk != 'rows'} for k, v in results[name].items()},
        )
    out_json = out_dir / f'eval_v3_{split}.json'
    out_json.write_text(json.dumps(report, default=float))
    (out_dir / f'cand_blobs_{split}.json').write_text(json.dumps(raw_blobs_all, default=float))
    print('written', out_json, flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--root', default=str(WORK_ROOT / 'Dataset/ocean_mesh_v1'))
    ap.add_argument('--split', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--T', type=int, default=0)
    ap.add_argument('--rules', default=None)
    ap.add_argument('--tta', action='store_true')
    ap.add_argument('--no-cache', action='store_true')
    a = ap.parse_args()
    eval_split(a.ckpt, a.root, a.split, a.out, T_override=a.T, rules_path=a.rules, save_cache=not a.no_cache, tta=a.tta)


if __name__ == '__main__':
    main()
