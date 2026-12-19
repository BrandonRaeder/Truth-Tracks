"""tracker_v3 side-by-side visual comparison generator (SAR | Reloc | Ground Truth | Claude Best | tracker_v3).

Produces crisp multi-panel comparison PNGs directly into our run directory (and optionally copies to the artifact dir)
showing:
  Panel 1: Raw SAR ch1 magnitude (dB) with true hull outline + raw displaced signature marker
  Panel 2: Relocated hull density (inputs_v3 w=51) at true position
  Panel 3: Claude's best model (`P6Dgeopool_mesh_cont`) predicted mask (red) vs Ground Truth hull (lime) + IoU & err_m
  Panel 4: Our `tracker_v3` predicted mask (cyan) vs Ground Truth hull (lime) + IoU & err_m
"""
from __future__ import annotations
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_TOOLS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_TOOLS / 'tracker_v2'))

import inputs_v3 as I3  # noqa: E402
import targets as TG  # noqa: E402
import decode_tune as DT  # noqa: E402


def _blob_stats(mask8: np.ndarray, gm: np.ndarray, ec, s, r0, r1, c0, c1):
    mp = mask8[r0:r1, c0:c1].astype(np.float32) / 255.0
    mb = mp >= 0.5
    gt_px = int(gm.sum())
    pr_px = int(mb.sum())
    inter = int((mb & gm).sum())
    union = max(int((mb | gm).sum()), 1)
    iou = inter / union
    if pr_px > 0:
        rr, cc = np.nonzero(mb)
        w = mp[mb]
        r_c = (rr * w).sum() / w.sum() + r0
        c_c = (cc * w).sum() / w.sum() + c0
        e_c = ec.x0 + c_c * ec.pix
        n_c = ec.y0 - r_c * ec.pix
        err = float(np.hypot(e_c - s['centre'][0], n_c - s['centre'][1]))
    else:
        err = float('nan')
    return mp, mb, iou, err, pr_px / max(gt_px, 1)


def make_comparison_grid(root: Path, split: str, claude_cache: Path, v3_cache: Path, v3_label: str,
                         cases: list[tuple[str, str, int]], out_png: Path, title: str):
    """cases: list of (clip_name, ship_id, frame_idx)."""
    nrows = len(cases)
    fig, axes = plt.subplots(nrows, 4, figsize=(16, 3.8 * nrows), dpi=130)
    if nrows == 1:
        axes = axes[None, :]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    for row_i, (cname, sid, k) in enumerate(cases):
        cdir = root / split / 'clips' / cname
        ec = I3.SarClip(cdir)
        lab = TG.Labels(cdir, with_truth=True)
        ships = lab.frame(k)
        s = next(x for x in ships if x['id'] == sid)
        mdl = lab.ships[s['idx']].get('model', '')
        cen = s['centre']
        tc = int(round((cen[0] - ec.x0) / ec.pix))
        tr = int(round((ec.y0 - cen[1]) / ec.pix))
        hw = max(90, int(1.1 * s['length'] / ec.pix))
        r0, r1 = max(0, tr - hw), min(ec.n, tr + hw)
        c0, c1 = max(0, tc - hw), min(ec.n, tc + hw)

        z1, z2 = ec.frames([k], dev)
        geo = ec.geometry([k], dev)
        x, info = I3.build_products(z1, z2, geo, window=(r0, r1, c0, c1))
        mag_db = x[0, I3.CHANNELS.index('mag_db')].cpu().numpy() * 10.0
        rel_ch = 'reloc_hull_m' if 'reloc_hull_m' in I3.CHANNELS else 'reloc_hull_w51'
        rel_h = x[0, I3.CHANNELS.index(rel_ch)].cpu().numpy()
        del x, z1, z2

        gm = TG.instance_mask([s], ec.x0, ec.y0, ec.pix, ec.n, ec.n, (r0, r1, c0, c1)) > 0
        zc = np.load(claude_cache / f'{cname}.npz')
        zv = np.load(v3_cache / f'{cname}.npz')
        mp_c, mb_c, iou_c, err_c, ar_c = _blob_stats(zc['mask'][k], gm, ec, s, r0, r1, c0, c1)
        mp_v, mb_v, iou_v, err_v, ar_v = _blob_stats(zv['mask'][k], gm, ec, s, r0, r1, c0, c1)

        ax0, ax1, ax2, ax3 = axes[row_i]
        # Panel 1: SAR mag dB around true position
        ax0.imshow(mag_db, cmap='gray', vmin=-10, vmax=30, origin='upper')
        ax0.contour(gm.astype(float), levels=[0.5], colors='lime', linewidths=1.2)
        ax0.set_title(f"{cname} {mdl} ({s['length']:.0f}m)\nSAR mag (dB) + GT outline", fontsize=9)

        # Panel 2: v3 relocated hull density
        ax1.imshow(rel_h, cmap='inferno', vmin=0, vmax=max(2.5, float(rel_h.max())), origin='upper')
        ax1.contour(gm.astype(float), levels=[0.5], colors='lime', linewidths=1.2)
        ax1.set_title(f"inputs_v3 {rel_ch}\n+ GT outline (lime)", fontsize=9)

        # Panel 3: Claude P6Dgeopool_mesh_cont
        ax2.imshow(mag_db, cmap='gray', vmin=-10, vmax=25, origin='upper', alpha=0.55)
        ax2.imshow(np.ma.masked_where(mp_c < 0.2, mp_c), cmap='Reds', vmin=0.2, vmax=1.0, alpha=0.75, origin='upper')
        ax2.contour(gm.astype(float), levels=[0.5], colors='lime', linewidths=1.3)
        ax2.contour(mb_c.astype(float), levels=[0.5], colors='red', linewidths=1.0, linestyles='--')
        ax2.set_title(f"Claude Best (P6D cont)\nIoU={iou_c:.2f} | err={err_c:.1f}m | area={ar_c:.1f}x", fontsize=9)

        # Panel 4: Our tracker_v3
        ax3.imshow(mag_db, cmap='gray', vmin=-10, vmax=25, origin='upper', alpha=0.55)
        ax3.imshow(np.ma.masked_where(mp_v < 0.2, mp_v), cmap='cool', vmin=0.2, vmax=1.0, alpha=0.75, origin='upper')
        ax3.contour(gm.astype(float), levels=[0.5], colors='lime', linewidths=1.3)
        ax3.contour(mb_v.astype(float), levels=[0.5], colors='cyan', linewidths=1.0, linestyles='--')
        ax3.set_title(f"{v3_label}\nIoU={iou_v:.2f} | err={err_v:.1f}m | area={ar_v:.1f}x", fontsize=9)

        for ax in (ax0, ax1, ax2, ax3):
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(title, fontsize=12, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)
    print('saved visual comparison:', out_png, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(WORK_ROOT / 'Dataset/ocean_mesh_v1'))
    ap.add_argument('--split', default='val')
    ap.add_argument('--claude-cache', required=True)
    ap.add_argument('--v3-cache', required=True)
    ap.add_argument('--v3-label', required=True)
    ap.add_argument('--out-small', required=True)
    ap.add_argument('--out-all', required=True)
    a = ap.parse_args()

    root = Path(a.root)
    # 6 diverse small boats (<40m) on val
    small_cases = [
        ('c000049', 'ship_0000', 9),   # Workboat 18m (Claude was 90x bloated!)
        ('c000051', 'ship_0000', 9),   # Motoryacht 24.4m (Claude was 44x bloated!)
        ('c000019', 'ship_0000', 9),   # NewPlayerBoat 25m (Claude was 38x bloated, 39m off!)
        ('c000045', 'ship_0001', 9),   # Tug 30m (Claude was 27x bloated!)
        ('c000054', 'ship_0000', 9),   # Tug 30m (Claude was 34m off!)
        ('c000002', 'ship_0001', 9),   # Trawler 38m (Claude was 16x bloated!)
    ]
    make_comparison_grid(
        root, a.split, Path(a.claude_cache), Path(a.v3_cache), a.v3_label,
        small_cases, Path(a.out_small),
        f"Small Boats (18-38 m) — Claude Best vs {a.v3_label} (val, frame 9)",
    )
    # 4 medium/large/vlarge ships on val (pick dynamically from val labels)
    med_cases = []
    for lo, hi in [(40, 70), (70, 100), (100, 180), (200, 400)]:
        for c in sorted((root / a.split / 'clips').glob('c*')):
            lab = json.loads((c / 'labels/labels.json').read_text())
            hit = [s for s in lab['ships'] if not s.get('ignore') and lo <= s['length_m'] < hi]
            if hit:
                med_cases.append((c.name, hit[0]['id'], 9))
                break
    make_comparison_grid(
        root, a.split, Path(a.claude_cache), Path(a.v3_cache), a.v3_label,
        med_cases, Path(a.out_all),
        f"Medium to Very Large Ships (40-335 m) — Claude Best vs {a.v3_label} (val, frame 9)",
    )


if __name__ == '__main__':
    main()
