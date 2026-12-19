"""tracker_v3 trainer: fast, unbiased, leak-free, properly checkpointed.

Fixes over tracker_v2/train.py:
 1. Unbiased loss (losses_v3.py): symmetric Focal BCE + Global Unweighted Dice + Local Per-Instance Unweighted Dice
    + Size-Adaptive Centre + Offset + Heteroscedastic Ground Velocity + Hull Geometry.
 2. Fixed checkpoint selection: `best.pt` is selected STRICTLY by the mask/unified decoder F1 on 24 val clips x 3 frames
    (72 frames), never hijacked by early coarse centre-head spikes! Also tracks `best_iou.pt` and `last.pt`.
 3. Full-frame product caching per clip during validation (16x faster tiled eval!).
 4. Small-boat-aware crop sampling (25% small boat, 60% other ship, 15% empty sea) WITHOUT distorting pixel FG:BG weights.
 5. Mild complex thermal-noise & gain augmentation to prevent memorizing the 45 frozen training ocean seas.
 6. Logs EVERY loss component + per-component encoder gradient norms + mask IoU + empty-clip FPs.
"""
from __future__ import annotations
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
REPO_TOOLS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_TOOLS / 'tracker_v2'))

import inputs_v3 as I3  # noqa: E402
import losses_v3 as L3  # noqa: E402
import decode_v3 as D3  # noqa: E402
from model_v3 import build_model, n_params, N_OUT  # noqa: E402
import targets as TG  # noqa: E402
import evalv3 as E3  # noqa: E402


def clip_list(root: str | Path, split: str) -> list[Path]:
    return [
        c for c in sorted((Path(root) / split / 'clips').glob('c*'))
        if (c / 'state.json').is_file() and (c / 'sar' / 'ch1.npy').is_file()
    ]


class BalancedCropSet(Dataset):
    """Samples crops with explicit small-boat & empty-sea balance (zero pixel-weight distortion)."""

    def __init__(self, clips: list[Path], crop: int = 640, T: int = 10, n_out: int = 4,
                 p_empty: float = 0.15, p_small: float = 0.25, length: int = 200000, seed: int = 0):
        self.clips = clips
        self.crop, self.T, self.n_out = crop, T, n_out
        self.p_empty, self.p_small = p_empty, p_small
        self.length, self.seed = length, seed
        # Categorize clips once (read-only labels for sampling index only)
        self.empty_clips = []
        self.small_clips = []
        self.ship_clips = []
        for c in clips:
            lab = json.loads((c / 'labels' / 'labels.json').read_text())
            scored = [s for s in lab['ships'] if not s.get('ignore')]
            if not scored:
                self.empty_clips.append(c)
            else:
                self.ship_clips.append(c)
                if any(s['length_m'] < 40.0 for s in scored):
                    self.small_clips.append(c)

    def __len__(self):
        return self.length

    def __getitem__(self, i: int):
        rng = np.random.default_rng([self.seed, i, int(time.time() * 1000) % (2 ** 31)])
        u = rng.uniform()
        if u < self.p_empty and self.empty_clips:
            cdir = self.empty_clips[int(rng.integers(len(self.empty_clips)))]
            focus = 'random'
        elif u < self.p_empty + self.p_small and self.small_clips:
            cdir = self.small_clips[int(rng.integers(len(self.small_clips)))]
            focus = 'small'
        else:
            pool = self.ship_clips if self.ship_clips else self.clips
            cdir = pool[int(rng.integers(len(pool)))]
            focus = 'ship' if rng.uniform() < 0.88 else 'random'
        return make_sample(cdir, rng, self.crop, self.T, self.n_out, focus=focus)


def make_sample(cdir: Path, rng, crop: int, T: int, n_out: int, focus: str = 'ship'):
    ec = I3.SarClip(cdir)
    lab = TG.Labels(cdir)
    n = ec.n
    t0 = int(rng.integers(0, ec.nf - T + 1))
    frames = list(range(t0, t0 + T))
    out_local = sorted(rng.choice(T, min(n_out, T), replace=False).tolist())
    mid_ships = [s for s in lab.frame(frames[T // 2]) if not s['ignore']]
    if focus == 'small':
        cand = [s for s in mid_ships if s['length'] < 40.0] or mid_ships
    elif focus == 'ship':
        cand = mid_ships
    else:
        cand = []
    if cand:
        s = cand[int(rng.integers(len(cand)))]
        cc = (s['centre'][0] - ec.x0) / ec.pix + rng.uniform(-crop / 3.0, crop / 3.0)
        rr = (ec.y0 - s['centre'][1]) / ec.pix + rng.uniform(-crop / 3.0, crop / 3.0)
    else:
        cc = rng.uniform(crop / 2.0, n - crop / 2.0)
        rr = rng.uniform(crop / 2.0, n - crop / 2.0)
    c0 = int(np.clip(round(cc - crop / 2.0), 0, n - crop))
    r0 = int(np.clip(round(rr - crop / 2.0), 0, n - crop))
    window = (r0, r0 + crop, c0, c0 + crop)
    r1, c1 = r0 + crop, c0 + crop
    raw = [np.stack([a[k] for k in frames]) for a in ec.ch]

    S = len(lab.ships)
    inst = np.zeros((len(out_local), crop, crop), np.int16)
    cen = np.full((len(out_local), max(S, 1), 2), -1e4, np.float32)
    area = np.zeros((len(out_local), max(S, 1)), np.float32)
    vel = np.zeros((len(out_local), max(S, 1), 2), np.float32)
    hd = np.zeros((len(out_local), max(S, 1), 2), np.float32)
    valid = np.ones((len(out_local), crop, crop), np.uint8)
    for j, lo in enumerate(out_local):
        sh_all = lab.frame(frames[lo])
        sh = [s for s in sh_all if not s['ignore']]
        ig = [s for s in sh_all if s['ignore']]
        if ig:
            from scipy.ndimage import binary_dilation
            valid[j] = ~binary_dilation(TG.instance_mask(ig, ec.x0, ec.y0, ec.pix, n, n, window) > 0, iterations=20)
        inst[j] = TG.instance_mask(sh, ec.x0, ec.y0, ec.pix, n, n, window)
        for s in sh:
            cen[j, s['idx']] = [(s['centre'][0] - ec.x0) / ec.pix - c0, (ec.y0 - s['centre'][1]) / ec.pix - r0]
            area[j, s['idx']] = float((inst[j] == s['idx'] + 1).sum())
            vel[j, s['idx']] = s['vel']
            hd[j, s['idx']] = [math.sin(math.radians(s['heading_deg'])), math.cos(math.radians(s['heading_deg']))]
    length = np.array([s['length_m'] for s in lab.ships] or [0.0], np.float32)
    beam = np.array([s['beam_m'] for s in lab.ships] or [0.0], np.float32)
    fr = [ec.meta['frames'][k] for k in frames]
    geo = dict(
        rate=float(ec.meta['channels']['ati_phase_rad_per_mps_los']),
        wavelength=float(ec.meta['radar']['wavelength_m']),
        pix=ec.pix, x0=ec.x0, y0=ec.y0,
        K=np.array([f['shift_en_m_per_mps_los'] for f in fr], np.float32),
        look=np.array([f['look_enu'] for f in fr], np.float32),
        iso=np.array([f['iso_range_en'] for f in fr], np.float32),
        pc1=np.array([f['phase_centre_1_enu_m'] for f in fr], np.float64),
        times=np.array([f['t_center_s'] for f in fr], np.float32),
    )
    return dict(
        raw1=torch.from_numpy(raw[0]),
        raw2=torch.from_numpy(raw[1]),
        window=window,
        out_local=out_local,
        inst=torch.from_numpy(inst),
        cen=torch.from_numpy(cen),
        area=torch.from_numpy(area),
        vel=torch.from_numpy(vel),
        valid=torch.from_numpy(valid),
        length=torch.from_numpy(length),
        beam=torch.from_numpy(beam),
        hd=torch.from_numpy(hd),
        geo=geo,
        gvec=torch.from_numpy(ec.geom_vector()),
    )


def to_device_geo(geo: dict, dev: str) -> dict:
    g = dict(geo)
    for k in ('K', 'look', 'iso', 'pc1', 'times'):
        g[k] = torch.as_tensor(geo[k]).to(dev)
    return g


def build_sample_inputs(s: dict, dev: str, noise_aug: bool = False, reloc_wins: tuple[int, int, int] = I3.RELOC_WINS):
    z1 = s['raw1'].to(dev, non_blocking=True).float()
    z2 = s['raw2'].to(dev, non_blocking=True).float()
    z1 = torch.complex(z1[..., 0], z1[..., 1])
    z2 = torch.complex(z2[..., 0], z2[..., 1])
    if noise_aug:
        # 1. Exact global complex RCS gain (+/-3 dB) & global carrier phase rotation (preserves ATI phase diff exactly!)
        if np.random.random() < 0.60:
            gain = 10.0 ** (float(np.random.uniform(-3.0, 3.0)) / 20.0)
            ph0 = float(np.random.uniform(0.0, 2.0 * math.pi))
            rot = complex(gain * math.cos(ph0), gain * math.sin(ph0))
            z1 = z1 * rot
            z2 = z2 * rot
        # 2. Goldilocks independent complex thermal noise (-14.0 to -7.5 dB rel sea): breaks frozen-sea overfitting without washing out dim small boats!
        if np.random.random() < 0.55:
            sea_db = I3.sea_level_db(z1)
            rel_db = float(np.random.uniform(-14.0, -7.5))
            sig = math.sqrt(0.5 * (10.0 ** ((sea_db + rel_db) / 10.0)))
            z1 = z1 + torch.complex(torch.randn_like(z1.real) * sig, torch.randn_like(z1.imag) * sig)
            z2 = z2 + torch.complex(torch.randn_like(z2.real) * sig, torch.randn_like(z2.imag) * sig)
    geo = to_device_geo(s['geo'], dev)
    x, info = I3.build_products(z1, z2, geo, window=s['window'], reloc_wins=reloc_wins)
    return x, geo, info


# ---- Exact D4 equivariant augmentation
def vec_matrix(k: int, flip: bool) -> np.ndarray:
    M = np.array([[-1.0, 0.0], [0.0, 1.0]]) if flip else np.eye(2)
    Rm = np.array([[0.0, -1.0], [1.0, 0.0]])
    for _ in range(k % 4):
        M = Rm @ M
    return M


def aug_spatial(t: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if flip:
        t = torch.flip(t, (-1,))
    return torch.rot90(t, k, (-2, -1)) if k % 4 else t


def augment(x: torch.Tensor, tgt: dict, gvec: torch.Tensor, k: int, flip: bool):
    if k % 4 == 0 and not flip:
        return x, tgt, gvec
    h = x.shape[-1]
    M = torch.as_tensor(vec_matrix(k, flip), dtype=x.dtype, device=x.device)
    x = aug_spatial(x, k, flip).clone()
    ci = {c: i for i, c in enumerate(I3.CHANNELS)}
    for a, b in I3.VEC_CH:
        e, n = x[:, ci[a]].clone(), x[:, ci[b]].clone()
        x[:, ci[a]] = M[0, 0] * e + M[0, 1] * n
        x[:, ci[b]] = M[1, 0] * e + M[1, 1] * n
    tgt = dict(tgt)
    tgt['inst'] = aug_spatial(tgt['inst'], k, flip)
    if 'valid' in tgt:
        tgt['valid'] = aug_spatial(tgt['valid'], k, flip)
    cen = tgt['cen'].clone()
    c, r = cen[..., 0].clone(), cen[..., 1].clone()
    if flip:
        c = (h - 1) - c
    for _ in range(k % 4):
        r, c = (h - 1) - c, r
    cen[..., 0], cen[..., 1] = c, r
    tgt['cen'] = cen
    for key in ('vel', 'hd'):
        v = tgt[key]
        tgt[key] = torch.stack([M[0, 0] * v[..., 0] + M[0, 1] * v[..., 1],
                                M[1, 0] * v[..., 0] + M[1, 1] * v[..., 1]], -1)
    g = gvec.clone()
    for a, b in I3.GEOM_VEC_PAIRS:
        e, n = g[a].clone(), g[b].clone()
        g[a], g[b] = M[0, 0] * e + M[0, 1] * n, M[1, 0] * e + M[1, 1] * n
    if flip:
        for idx_ in I3.GEOM_VEC_ODD:
            g[idx_] = -g[idx_]
    return x, tgt, g


_TILE_WIN_CACHE = {}


def _tile_weight(tile: int, margin: int, dev: str) -> torch.Tensor:
    key = (tile, margin, str(dev))
    if key not in _TILE_WIN_CACHE:
        w1 = torch.ones(tile, dtype=torch.float32, device=dev)
        if margin > 0:
            t = torch.linspace(0.0, math.pi, margin, device=dev)
            ramp = 0.05 + 0.95 * 0.5 * (1.0 - torch.cos(t))
            w1[:margin] = ramp
            w1[-margin:] = ramp.flip(0)
        _TILE_WIN_CACHE[key] = (w1[:, None] * w1[None, :])[None, None]
    return _TILE_WIN_CACHE[key]


# ---- Fast full-frame tiled inference with 2D raised-cosine feathering (eliminates hard tile seams!)
def _hflip_inputs(x: torch.Tensor, gvec: torch.Tensor):
    """Exact horizontal-flip D4 equivariant transform on [T, C, H, W] and gvec [16]."""
    xf = torch.flip(x, (-1,)).clone()
    ci = {c: i for i, c in enumerate(I3.CHANNELS)}
    for a, _b in I3.VEC_CH:
        xf[:, ci[a]] = -xf[:, ci[a]]
    gf = gvec.clone()
    for a, _b in I3.GEOM_VEC_PAIRS:
        gf[a] = -gf[a]
    for idx_ in I3.GEOM_VEC_ODD:
        gf[idx_] = -gf[idx_]
    return xf, gf


@torch.no_grad()
def infer_frames_v3(model, cdir: Path, frames: list[int], out_local: list[int], dev: str,
                    tile: int = 640, stride: int = 0, reloc_wins: tuple[int, int, int] = I3.RELOC_WINS,
                    tta: bool = False):
    ec = I3.SarClip(cdir)
    n = ec.n
    if stride <= 0:
        # Choose minimum grid covering n with ~20% overlap (e.g. tile=640->4x4 stride 453, tile=768->3x3 stride 616 with 152px overlap!)
        n_tiles = max(2, math.ceil((n - tile) / max(1, int(tile * 0.81))) + 1)
        stride = max(1, (n - tile) // (n_tiles - 1))
    z1, z2 = ec.frames(frames, dev)
    geo = ec.geometry(frames, dev)
    x_full, _ = I3.build_products(z1, z2, geo, window=None, reloc_wins=reloc_wins)   # [T, C, 2000, 2000] computed ONCE!
    del z1, z2
    gvec = torch.from_numpy(ec.geom_vector()).to(dev)
    starts = sorted(set(list(range(0, n - tile, stride)) + [n - tile]))
    win = _tile_weight(tile, min(96, max(16, (tile - stride) // 2)), dev)   # [1, 1, tile, tile]
    # Accumulate: 0=mask_p, 1=heat_p, 2=off_e, 3=off_n, 4=ve, 5=vn, 6=lve, 7=lvn
    acc = torch.zeros((len(out_local), 8, n, n), dtype=torch.float32, device=dev)
    cnt = torch.zeros((1, 1, n, n), dtype=torch.float32, device=dev)
    for r0 in starts:
        for c0 in starts:
            xt = x_full[:, :, r0:r0 + tile, c0:c0 + tile]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = model(xt, geo['times'], gvec, out_local)
            p0 = torch.sigmoid(o[:, 0:1])
            p1 = torch.sigmoid(o[:, 1:2])
            reg = o[:, 2:8]
            if tta:
                xtf, gf = _hflip_inputs(xt, gvec)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    of = model(xtf, geo['times'], gf, out_local)
                of = torch.flip(of, (-1,))
                p0 = 0.5 * (p0 + torch.sigmoid(of[:, 0:1]))
                p1 = 0.5 * (p1 + torch.sigmoid(of[:, 1:2]))
                regf = of[:, 2:8].clone()
                regf[:, 0] = -regf[:, 0]   # off_e flips sign
                regf[:, 2] = -regf[:, 2]   # ve flips sign
                reg = 0.5 * (reg + regf)
            acc[:, 0:1, r0:r0 + tile, c0:c0 + tile] += p0 * win
            acc[:, 1:2, r0:r0 + tile, c0:c0 + tile] += p1 * win
            acc[:, 2:8, r0:r0 + tile, c0:c0 + tile] += reg * win
            cnt[:, :, r0:r0 + tile, c0:c0 + tile] += win
    del x_full
    return acc / cnt.clamp(min=1e-6), ec


@torch.no_grad()
def quick_val(model, clips: list[Path], dev: str, frames=(4, 9, 14), T: int = 10, tile: int = 640,
              reloc_wins: tuple[int, int, int] = I3.RELOC_WINS):
    """Fast, consistent validation strictly on mask/unified decoder across 24 clips x 3 frames."""
    res = {}
    for cdir in clips:
        ec0 = I3.SarClip(cdir)
        dets = [[] for _ in range(ec0.nf)]
        done_f = set()
        for f in frames:
            if f in done_f:
                continue
            t0 = int(np.clip(f - T // 2, 0, ec0.nf - T))
            fr = list(range(t0, t0 + T))
            pick = [ff for ff in frames if ff not in done_f and (t0 + 1 <= ff <= t0 + T - 2 or (t0 == 0 and ff == 0) or (t0 + T == ec0.nf and ff == ec0.nf - 1))]
            if f not in pick:
                pick.append(f)
            pick = sorted(set(pick))
            out_local = [ff - t0 for ff in pick]
            out, _ = infer_frames_v3(model, cdir, fr, out_local, dev, tile=tile, reloc_wins=reloc_wins)
            out_np = out.cpu().numpy()
            for q, ff in enumerate(pick):
                dets[ff] = D3.decode_frame(
                    out_np[q, 0], out_np[q, 1], ec0,
                    off_e=out_np[q, 2], off_n=out_np[q, 3],
                    ve_map=out_np[q, 4], vn_map=out_np[q, 5],
                    lve_map=out_np[q, 6], lvn_map=out_np[q, 7],
                    mask_thr=0.5, min_px=8, heat_min=0.0, use_offset=True, use_vel=False,
                )
                done_f.add(ff)
        r = E3.evaluate_clip(cdir, dets, score_thr=0.3, track=False, grid=(ec0.x0, ec0.y0, ec0.pix, ec0.n, ec0.n))
        r['rows'] = [x for x in r['rows'] if x['frame'] in frames]
        r['false_dets'] = [r['false_dets'][f] for f in frames]
        res[cdir.name] = r

    rows = [x for v in res.values() for x in v['rows']]
    tp = sum(x['hit'] for x in rows)
    fn = len(rows) - tp
    fp = sum(sum(v['false_dets']) for v in res.values()) + sum((x['matched'] and not x['hit']) for x in rows)
    f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
    errs = [x['err_m'] for x in rows if x['matched']]
    ious = [x['iou'] for x in rows if 'iou' in x]
    s_rows = [x for x in rows if x['length'] < 40.0]
    s_hit = float(np.mean([x['hit'] for x in s_rows])) if s_rows else 0.0
    s_iou = float(np.mean([x['iou'] for x in s_rows if 'iou' in x])) if any('iou' in x for x in s_rows) else 0.0
    em_fp = float(np.mean([np.mean(v['false_dets']) for v in res.values() if v['n_ships'] == 0] or [0.0]))
    return dict(
        f1=f1, tp=int(tp), fp=int(fp), fn=int(fn), ship_frames=len(rows),
        matched=float(np.mean([x['matched'] for x in rows])) if rows else 0.0,
        place_med=float(np.median(errs)) if errs else float('nan'),
        iou=float(np.mean(ious)) if ious else 0.0,
        small_hit=s_hit, small_iou=s_iou,
        empty_fp_pf=em_fp,
    )


def param_groups(model, wd: float):
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or n_.endswith('.bias') else decay).append(p)
    return [dict(params=decay, weight_decay=wd), dict(params=no_decay, weight_decay=0.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(WORK_ROOT / 'Dataset/ocean_mesh_v1'))
    ap.add_argument('--extra-train', default='', help='Optional comma-separated extra train roots (each containing train/clips/c*)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--arch', default='P3v3', choices=['P3v3', 'HybridGeoV3', 'HybridGeoV3Vel', 'HybridGeoV3L', 'HybridGeoV3LVel'])
    ap.add_argument('--minutes', type=float, default=180.0)
    ap.add_argument('--steps', type=int, default=0)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--warmup', type=int, default=300)
    ap.add_argument('--accum', type=int, default=2)
    ap.add_argument('--crop', type=int, default=640)
    ap.add_argument('--frames', type=int, default=10)
    ap.add_argument('--n-out', type=int, default=4)
    ap.add_argument('--chunk', type=int, default=5)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--eval-every-min', type=float, default=30.0)
    ap.add_argument('--eval-clips', type=int, default=24)
    ap.add_argument('--ckpt-every-min', type=float, default=30.0)
    ap.add_argument('--grad-every', type=int, default=200)
    ap.add_argument('--noise-aug', action='store_true')
    ap.add_argument('--drop-path', type=float, default=0.0)
    ap.add_argument('--group-drop', type=float, default=0.0)
    ap.add_argument('--reloc-wins', default='15,45,95')
    ap.add_argument('--no-aug', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--init', default=None)
    ap.add_argument('--resume', default=None)
    ap.add_argument('--progress0', type=float, default=0.0)
    a = ap.parse_args()

    reloc_wins = tuple(int(v) for v in a.reloc_wins.split(','))
    assert len(reloc_wins) == 3, f'Expected 3 reloc wins, got {reloc_wins}'

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda'
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_clips = clip_list(a.root, 'train')
    if a.extra_train:
        for er in [s.strip() for s in a.extra_train.split(',') if s.strip()]:
            extra_c = clip_list(er, 'train')
            print(f"Added {len(extra_c)} extra training clips from {er}", flush=True)
            train_clips = train_clips + extra_c
    val_clips = clip_list(a.root, 'val')
    # Deterministic stratified val subset: include ALL clips with small boats + empty clips + random others up to eval_clips
    small_v, empty_v, other_v = [], [], []
    for c in val_clips:
        lab = json.loads((c / 'labels' / 'labels.json').read_text())
        sc_ = [s for s in lab['ships'] if not s.get('ignore')]
        if not sc_:
            empty_v.append(c)
        elif any(s['length_m'] < 40.0 for s in sc_):
            small_v.append(c)
        else:
            other_v.append(c)
    rngv = np.random.default_rng(42)
    ev_clips = list(small_v[:10]) + list(empty_v[:4])
    rem = max(0, a.eval_clips - len(ev_clips))
    if rem and other_v:
        ev_clips += [other_v[i] for i in sorted(rngv.choice(len(other_v), min(rem, len(other_v)), replace=False))]
    ev_clips = sorted(set(ev_clips))

    model = build_model(a.arch, I3.GROUP_SLICES, chunk=a.chunk, drop_path=a.drop_path, group_drop=a.group_drop).to(dev)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(param_groups(model, a.wd), lr=a.lr, betas=(0.9, 0.99))

    resume_ck = None
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model_raw'])
        ema.load_state_dict(ck['model'])
        resume_ck = ck
    elif a.init:
        ck = torch.load(a.init, map_location=dev, weights_only=False)
        miss, unexp = model.load_state_dict(ck['model'], strict=False)
        ema.load_state_dict(model.state_dict())
        print(f"initialised from {a.init} (step {ck.get('step')}, missing={len(miss)}, unexpected={len(unexp)})", flush=True)

    meta_out = dict(
        args=vars(a),
        params=n_params(model),
        train_clips=len(train_clips),
        val_clips=len(val_clips),
        eval_clips=[c.name for c in ev_clips],
        channels=I3.CHANNELS,
        groups=[g for g, _ in I3.GROUPS],
        loss_weights=L3.W_LOSS,
    )
    (out / 'run.json').write_text(json.dumps(meta_out, indent=1))
    print(f"tracker_v3 {a.arch}: {n_params(model)/1e6:.2f}M params | T={a.frames} n_out={a.n_out} | train={len(train_clips)} val={len(val_clips)} ev={len(ev_clips)} | noise_aug={a.noise_aug}", flush=True)

    ds = BalancedCropSet(train_clips, crop=a.crop, T=a.frames, n_out=a.n_out, seed=a.seed)
    dl = DataLoader(ds, batch_size=None, shuffle=True, num_workers=a.workers,
                    persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers > 0 else None)
    it = iter(dl)

    loss_keys = ('bce', 'gdice', 'idice', 'coarse', 'centre', 'offset', 'vel', 'geo')
    log = open(out / 'train_log.csv', 'a')
    if log.tell() == 0:
        log.write('step,minutes,lr,total,' + ','.join(loss_keys) + ',grad_norm,clip_thr,clipped,progress,step_s,data_s,prod_s\n')
    glog = open(out / 'grad_log.csv', 'a')
    if glog.tell() == 0:
        glog.write('step,' + ','.join(loss_keys) + '\n')
    elog = open(out / 'val_log.csv', 'a')
    if elog.tell() == 0:
        elog.write('step,minutes,f1,tp,fp,fn,ship_frames,matched,place_med,iou,small_hit,small_iou,empty_fp_pf\n')

    t_start = time.time()
    train_s = 0.0
    step = 0
    norms = []
    best_f1 = -1.0
    best_iou = -1.0
    last_eval = last_ckpt = 0.0

    if resume_ck is not None and 'opt' in resume_ck:
        opt.load_state_dict(resume_ck['opt'])
        step = int(resume_ck['step'])
        train_s = float(resume_ck['train_s'])
        norms = list(resume_ck.get('norms', []))
        best_f1 = float(resume_ck.get('best_f1', -1.0))
        best_iou = float(resume_ck.get('best_iou', -1.0))
        last_eval = float(resume_ck.get('last_eval', 0.0))
        last_ckpt = float(resume_ck.get('last_ckpt', 0.0))
        print(f"exact resume from {a.resume}: step {step}, {train_s/60:.1f} min done, best_f1={best_f1:.4f}", flush=True)

    enc_params = [p for p in model.encoder_parameters() if p.ndim > 1]

    while True:
        t0 = time.time()
        minutes = train_s / 60.0
        progress = (step / a.steps) if a.steps else min(1.0, minutes / a.minutes)
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.5 * (1.0 + math.cos(math.pi * progress)) * 0.98 + 0.02)
        for gp in opt.param_groups:
            gp['lr'] = lr
        opt.zero_grad(set_to_none=True)

        parts_acc = {}
        data_s = prod_s = 0.0
        do_grad = (step % a.grad_every == 0) and step > 0
        gn_terms = {}

        for j in range(a.accum):
            td = time.time()
            s = next(it)
            data_s += time.time() - td
            tp_ = time.time()
            x, geo, _ = build_sample_inputs(s, dev, noise_aug=a.noise_aug, reloc_wins=reloc_wins)
            tgt = {k: s[k].to(dev, non_blocking=True) for k in ('inst', 'valid', 'hd', 'length', 'beam', 'cen', 'area', 'vel')}
            gvec = s['gvec'].to(dev, non_blocking=True)
            if not a.no_aug:
                x, tgt, gvec = augment(x, tgt, gvec, int(np.random.randint(4)), bool(np.random.randint(2)))
            prod_s += time.time() - tp_
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = model(x, geo['times'], gvec, s['out_local'])
            eff_prog = a.progress0 + (1.0 - a.progress0) * progress
            total, parts = L3.compute_losses(o, tgt, eff_prog)
            if do_grad and j == 0:
                for k_ in loss_keys:
                    v_ = parts[k_]
                    if v_.requires_grad:
                        g = torch.autograd.grad(L3.W_LOSS[k_] * v_, enc_params, retain_graph=True, allow_unused=True)
                        gn_terms[k_] = float(torch.sqrt(sum((x_ ** 2).sum() for x_ in g if x_ is not None)))
                    else:
                        gn_terms[k_] = 0.0
            (total / a.accum).backward()
            for k_, v_ in parts.items():
                parts_acc[k_] = parts_acc.get(k_, 0.0) + float(v_.detach()) / a.accum
            parts_acc['total'] = parts_acc.get('total', 0.0) + float(total.detach()) / a.accum

        gnorm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None)))
        clip_thr = max(5.0, 10.0 * float(np.median(norms[-200:]))) if len(norms) >= 20 else 50.0
        clipped = gnorm > clip_thr
        if not math.isfinite(gnorm):
            print(f"non-finite grad at step {step}, skipped", flush=True)
            opt.zero_grad(set_to_none=True)
        else:
            if clipped:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_thr)
            opt.step()
            norms.append(gnorm)
            with torch.no_grad():
                dcy = min(a.ema, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(dcy).add_(pm.detach(), alpha=1.0 - dcy)

        dt = time.time() - t0
        train_s += dt
        step += 1

        log.write('%d,%.3f,%.3e,%.4f,%s,%.3f,%.2f,%d,%.3f,%.3f,%.3f,%.3f\n' % (
            step, train_s / 60.0, lr, parts_acc['total'],
            ','.join('%.4f' % parts_acc[k_] for k_ in loss_keys),
            gnorm, min(clip_thr, 1e6), int(clipped), progress, dt, data_s, prod_s,
        ))
        if gn_terms:
            glog.write('%d,%s\n' % (step, ','.join('%.4f' % gn_terms[k_] for k_ in loss_keys)))
            glog.flush()
        if step % 25 == 0:
            log.flush()
            print('step %5d | %5.1f min | lr %.2e | tot %.3f [bce %.3f gd %.3f id %.3f cen %.3f off %.3f vel %.3f geo %.3f] | |g| %5.2f | %.2fs (d %.2f p %.2f)' % (
                step, train_s / 60.0, lr, parts_acc['total'],
                parts_acc['bce'], parts_acc['gdice'], parts_acc['idice'], parts_acc['centre'],
                parts_acc['offset'], parts_acc['vel'], parts_acc['geo'], gnorm, dt, data_s, prod_s,
            ), flush=True)

        done = (a.steps and step >= a.steps) or (not a.steps and train_s / 60.0 >= a.minutes)
        if ev_clips and (train_s / 60.0 - last_eval >= a.eval_every_min or done):
            last_eval = train_s / 60.0
            te = time.time()
            torch.cuda.empty_cache()
            ema.eval()
            r = quick_val(ema, ev_clips, dev, frames=(4, 9, 14), T=a.frames, tile=a.crop, reloc_wins=reloc_wins)
            torch.cuda.empty_cache()
            elog.write('%d,%.2f,%.4f,%d,%d,%d,%d,%.4f,%.2f,%.4f,%.4f,%.4f,%.3f\n' % (
                step, train_s / 60.0, r['f1'], r['tp'], r['fp'], r['fn'], r['ship_frames'],
                r['matched'], r['place_med'], r['iou'], r['small_hit'], r['small_iou'], r['empty_fp_pf'],
            ))
            elog.flush()
            print('  VAL @ %.1f min (step %d): F1=%.4f (tp=%d fp=%d fn=%d/%d) med=%.1fm IoU=%.3f | small hit=%.2f IoU=%.3f | empty_fp/f=%.2f [%.0fs]' % (
                train_s / 60.0, step, r['f1'], r['tp'], r['fp'], r['fn'], r['ship_frames'],
                r['place_med'], r['iou'], r['small_hit'], r['small_iou'], r['empty_fp_pf'], time.time() - te,
            ), flush=True)
            ck_payload = dict(
                model=ema.state_dict(), model_raw=model.state_dict(),
                step=step, minutes=train_s / 60.0, f1=r['f1'], iou=r['iou'],
                val_metrics=r, arch=a.arch, frames=a.frames, crop=a.crop,
                reloc_wins=reloc_wins, channels=I3.CHANNELS,
            )
            if r['f1'] > best_f1:
                best_f1 = r['f1']
                torch.save(ck_payload, out / 'best.pt')
                print(f"    -> saved NEW best.pt (F1={best_f1:.4f}, IoU={r['iou']:.3f})", flush=True)
            if r['iou'] > best_iou:
                best_iou = r['iou']
                torch.save(ck_payload, out / 'best_iou.pt')

        if train_s / 60.0 - last_ckpt >= a.ckpt_every_min or done:
            last_ckpt = train_s / 60.0
            tmp_ck = out / 'last.tmp.pt'
            torch.save(dict(
                model=ema.state_dict(), model_raw=model.state_dict(),
                step=step, minutes=train_s / 60.0, arch=a.arch, frames=a.frames, channels=I3.CHANNELS,
                opt=opt.state_dict(), train_s=train_s, norms=norms[-200:],
                best_f1=best_f1, best_iou=best_iou, last_eval=last_eval, last_ckpt=last_ckpt,
            ), tmp_ck)
            tmp_ck.replace(out / 'last.pt')

        if done:
            break

    (out / 'done.json').write_text(json.dumps(dict(
        steps=step, train_minutes=train_s / 60.0, wall_minutes=(time.time() - t_start) / 60.0,
        best_f1=best_f1, best_iou=best_iou,
        median_grad_norm=float(np.median(norms)) if norms else None,
    ), indent=1))
    print(f"DONE: {step} steps, best_f1={best_f1:.4f}, best_iou={best_iou:.3f}", flush=True)


if __name__ == '__main__':
    main()
