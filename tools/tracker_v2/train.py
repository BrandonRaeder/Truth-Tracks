"""MIT. tracker_v2 trainer for ocean_easy_v1 (dual channel).

    python tools/tracker_v2/train.py --root $TT_WORK_ROOT/Dataset/ocean_easy_v1 --out $TT_WORK_ROOT/Runs/easy_dual_v1/<run> --minutes 45
    ... --lr-find            short LR range test, writes lr_find.csv and prints the suggested LR
    ... --off reloc          ablation: switch product groups off (comma list of group names from inputs.GROUPS)

Design (from the audit of FULL_P3_v1):
 * inputs = fixed classical products of inputs.py, computed on the GPU from the two complex channels (no labels involved);
 * ship-centred crops (80 %) plus random crops (20 %), 2 crops accumulated per optimiser step, 6 input frames, 3 decoded;
 * flips / 90-degree rotations applied AFTER the products, vector channels and geometry transformed consistently;
 * heads trained: mask, size class, centre (velocity / heading channels exist, not trained yet); no offset or yaw head;
 * "close before correct": mask BCE + dice and the centre focal loss on maps pooled to 0.75 / 3 / 6 / 12 / 24 / 48 m cells, the
   weight moving from coarse to fine over the first half of the run; centre Gaussians shrink from 60 m to 5 m; ships weighted
   equally (per-ship pixel weights); a distance term gives gradient to predictions that do not overlap any ship;
 * AdamW, no weight decay on biases and norms, warmup, cosine decay; gradient clipping only as a safety net (10 x the running
   median norm); EMA; per-loss-term gradient norms at the shared encoder logged; checkpoint chosen by val detection F1.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs as I  # noqa: E402
import targets as TG  # noqa: E402
from model import P3v2, n_params, load_compatible  # noqa: E402

SCALES = [1, 4, 8, 16, 32, 64]            # pooling cells in pixels: 0.75, 3, 6, 12, 24, 48 m
PIX = 0.75
W_LOSS = dict(mask=1.0, dice=1.0, centre=0.5, size=0.3, dist=0.5)
W_GEO = 0.3                # weight of the optional length / width / heading regression (head channels 4, 5, 8, 9)
LOSS_OPT = dict(geo=False, inst_dice=False)        # set from the command line (--geo-head, --inst-dice); off = the earlier behaviour
L_REF, B_REF = 100.0, 20.0   # targets: log(length / 100 m), log(width / 20 m), (cos 2a, sin 2a) of the hull axis in the image (east, north)
VEC_CH = [('shift_e', 'shift_n'), ('look_e', 'look_n'), ('k_e', 'k_n')]
GEOM_VEC_PAIRS = [(1, 2), (6, 7), (10, 11)]        # (sin az, cos az) = (east, north) of the scene->radar direction; platform velocity; K
GEOM_VEC_ODD = [3, 4]                               # squint, side: change sign under a reflection


def clip_list(root, split):
    return [c for c in sorted((Path(root) / split / 'clips').glob('c*')) if (c / 'state.json').is_file() and (c / 'sar' / 'ch1.npy').is_file()]


class CropSet(Dataset):
    def __init__(self, clips, crop=640, T=6, n_out=3, p_ship=0.8, length=100000, seed=0, mix_clips=None, mix_frac=0.0):
        self.clips, self.crop, self.T, self.n_out, self.p_ship, self.length, self.seed = clips, crop, T, n_out, p_ship, length, seed
        self.mix_clips, self.mix_frac = mix_clips or [], mix_frac       # a share of samples from a second clip list (e.g. the easy set)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, i, int(time.time() * 1000) % 2 ** 31])
        pool = self.mix_clips if (self.mix_clips and rng.uniform() < self.mix_frac) else self.clips
        cdir = pool[int(rng.integers(len(pool)))]
        return make_sample(cdir, rng, self.crop, self.T, self.n_out, self.p_ship)


def make_sample(cdir, rng, crop, T, n_out, p_ship, t0=None, window=None, out_local=None):
    ec = I.EasyClip(cdir)
    lab = TG.Labels(cdir)
    n = ec.n
    t0 = int(rng.integers(0, ec.nf - T + 1)) if t0 is None else t0
    frames = list(range(t0, t0 + T))
    out_local = sorted(rng.choice(T, n_out, replace=False).tolist()) if out_local is None else out_local
    if window is None:
        ships = [s for s in lab.frame(frames[T // 2]) if not s['ignore']]
        if ships and rng.uniform() < p_ship:
            s = ships[int(rng.integers(len(ships)))]
            cc = (s['centre'][0] - ec.x0) / ec.pix + rng.uniform(-crop / 3, crop / 3)
            rr = (ec.y0 - s['centre'][1]) / ec.pix + rng.uniform(-crop / 3, crop / 3)
        else:
            cc, rr = rng.uniform(crop / 2, n - crop / 2), rng.uniform(crop / 2, n - crop / 2)
        c0 = int(np.clip(round(cc - crop / 2), 0, n - crop))
        r0 = int(np.clip(round(rr - crop / 2), 0, n - crop))
        window = (r0, r0 + crop, c0, c0 + crop)
    r0, r1, c0, c1 = window
    h, w = r1 - r0, c1 - c0
    raw = [np.stack([a[k] for k in frames]) for a in ec.ch]                     # [T, n, n, 2] float16 each (full frames)
    S = len(lab.ships)
    inst = np.zeros((len(out_local), h, w), np.int16)
    cen = np.full((len(out_local), max(S, 1), 2), -1e4, np.float32)             # (col, row) in crop pixels
    area = np.zeros((len(out_local), max(S, 1)), np.float32)
    vel = np.zeros((len(out_local), max(S, 1), 2), np.float32)
    hd = np.zeros((len(out_local), max(S, 1), 2), np.float32)        # hull heading unit vector (east, north)
    dist = np.ones((len(out_local), h, w), np.float32)
    valid = np.ones((len(out_local), h, w), np.uint8)
    for j, lo in enumerate(out_local):
        sh_all = lab.frame(frames[lo])
        # ships marked ignore (in the data but failed the detectability audit): no target, and the area around their true
        # footprint (15 m margin) is excluded from every loss term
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
        if (inst[j] > 0).any():
            from scipy.ndimage import distance_transform_edt
            dist[j] = np.minimum(distance_transform_edt(inst[j] == 0) * PIX / 150.0, 1.0)
    size = np.array([TG.size_index(s['length_m']) for s in lab.ships] or [0], np.int64)
    length = np.array([s['length_m'] for s in lab.ships] or [0.0], np.float32)
    beam = np.array([s['beam_m'] for s in lab.ships] or [0.0], np.float32)
    fr = [ec.meta['frames'][k] for k in frames]
    geo = dict(rate=float(ec.meta['channels']['ati_phase_rad_per_mps_los']), wavelength=float(ec.meta['radar']['wavelength_m']), pix=ec.pix,
               x0=ec.x0, y0=ec.y0, K=np.array([f['shift_en_m_per_mps_los'] for f in fr], np.float32),
               look=np.array([f['look_enu'] for f in fr], np.float32), iso=np.array([f['iso_range_en'] for f in fr], np.float32),
               pc1=np.array([f['phase_centre_1_enu_m'] for f in fr], np.float64), times=np.array([f['t_center_s'] for f in fr], np.float32))
    return dict(raw1=torch.from_numpy(raw[0]), raw2=torch.from_numpy(raw[1]), window=window, out_local=out_local, frames=frames,
                inst=torch.from_numpy(inst), cen=torch.from_numpy(cen), area=torch.from_numpy(area), vel=torch.from_numpy(vel),
                dist=torch.from_numpy(dist), valid=torch.from_numpy(valid), size=torch.from_numpy(size), length=torch.from_numpy(length), beam=torch.from_numpy(beam), hd=torch.from_numpy(hd), n_ships=S, geo=geo,
                gvec=torch.from_numpy(ec.geom_vector()), clip=str(cdir))


def to_device_geo(geo, dev):
    g = dict(geo)
    for k in ('K', 'look', 'iso', 'pc1', 'times'):
        g[k] = torch.as_tensor(geo[k]).to(dev)
    return g


def build_inputs(s, dev):
    z1 = s['raw1'].to(dev).float()
    z2 = s['raw2'].to(dev).float()
    z1, z2 = torch.complex(z1[..., 0], z1[..., 1]), torch.complex(z2[..., 0], z2[..., 1])
    geo = to_device_geo(s['geo'], dev)
    x, info = I.classical_products(z1, z2, geo, window=s['window'])
    return x, geo, info


# ------------------------------------------------------------------------------------------------ augmentation
def vec_matrix(k, flip):
    M = np.array([[-1.0, 0.0], [0.0, 1.0]]) if flip else np.eye(2)
    Rm = np.array([[0.0, -1.0], [1.0, 0.0]])
    for _ in range(k % 4):
        M = Rm @ M
    return M


def aug_spatial(t, k, flip):
    if flip:
        t = torch.flip(t, (-1,))
    return torch.rot90(t, k, (-2, -1)) if k % 4 else t


def augment(x, tgt, gvec, k, flip):
    """x [T, C, h, w]; tgt dict(inst, dist [n, h, w], cen [n, S, 2], vel [n, S, 2]); square crops only"""
    if k % 4 == 0 and not flip:
        return x, tgt, gvec
    h = x.shape[-1]
    M = torch.as_tensor(vec_matrix(k, flip), dtype=x.dtype, device=x.device)
    x = aug_spatial(x, k, flip).clone()
    ci = {c: i for i, c in enumerate(I.CHANNELS)}
    for a, b in VEC_CH:
        e, n = x[:, ci[a]].clone(), x[:, ci[b]].clone()
        x[:, ci[a]] = M[0, 0] * e + M[0, 1] * n
        x[:, ci[b]] = M[1, 0] * e + M[1, 1] * n
    tgt = dict(tgt)
    tgt['inst'] = aug_spatial(tgt['inst'], k, flip)
    tgt['dist'] = aug_spatial(tgt['dist'], k, flip)
    if 'valid' in tgt:
        tgt['valid'] = aug_spatial(tgt['valid'], k, flip)
    cen = tgt['cen'].clone()
    c, r = cen[..., 0].clone(), cen[..., 1].clone()
    if flip:
        c = (h - 1) - c
    for _ in range(k % 4):                      # one CCW quarter turn: (r, c) -> (h - 1 - c, r)
        r, c = (h - 1) - c, r
    cen[..., 0], cen[..., 1] = c, r
    tgt['cen'] = cen
    v = tgt['vel']
    tgt['vel'] = torch.stack([M[0, 0] * v[..., 0] + M[0, 1] * v[..., 1], M[1, 0] * v[..., 0] + M[1, 1] * v[..., 1]], -1)
    if 'hd' in tgt:
        v = tgt['hd']
        tgt['hd'] = torch.stack([M[0, 0] * v[..., 0] + M[0, 1] * v[..., 1], M[1, 0] * v[..., 0] + M[1, 1] * v[..., 1]], -1)
    g = gvec.clone()
    for a, b in GEOM_VEC_PAIRS:
        e, n = g[a].clone(), g[b].clone()
        g[a], g[b] = M[0, 0] * e + M[0, 1] * n, M[1, 0] * e + M[1, 1] * n
    if flip:
        for i in GEOM_VEC_ODD:
            g[i] = -g[i]
    return x, tgt, g


# ------------------------------------------------------------------------------------------------ loss
def scale_weights(progress):
    c = (len(SCALES) - 1) * max(0.0, 1.0 - progress / 0.5)
    w = np.exp(-0.5 * (np.arange(len(SCALES)) - c) ** 2)
    w = w / w.sum()
    w = 0.9 * w
    w[0] += 0.1
    return w


def centre_sigma_px(progress):
    return 80.0 * (6.7 / 80.0) ** min(1.0, progress / 0.5)


POS_Y = 0.9      # centre positives: the core of the Gaussian (y >= 0.9, radius 0.46 sigma: 28 m early, 2.3 m at the end)


def focal(p, y, alpha=2.0, beta=4.0):
    """penalty-reduced focal loss (CornerNet form) with the Gaussian core as positives instead of a single pixel (the audit
    showed that one positive pixel per ship has a constant-prediction optimum the head never leaves). Returns (sum, n_pos)."""
    p = p.clamp(1e-5, 1 - 1e-5)
    pos = (y >= POS_Y).float()
    l = -(pos * (1 - p) ** alpha * torch.log(p) + (1 - pos) * (1 - y) ** beta * p ** alpha * torch.log(1 - p)).sum()
    return l, pos.sum()


def losses(out, tgt, progress):
    """out [n, N_OUT, h, w] fp32; tgt on device: inst [n, h, w], dist, cen [n, S, 2], area [n, S], size [S]"""
    n, _, h, w = out.shape
    inst = tgt['inst'].long().contiguous()
    S = tgt['area'].shape[1]
    t = (inst > 0).float()
    area = tgt['area']
    vis = (area > 0).float()
    nsh = vis.sum(1).clamp(min=1.0)                                             # ships visible per frame
    # per-pixel weight: each ship's pixels share 1 / n_ships; the sea shares 1 (sum = 2 per frame with ships)
    inv = torch.where(area > 0, 1.0 / area.clamp(min=1.0), torch.zeros_like(area))
    lut = torch.cat([torch.zeros(n, 1, device=out.device), inv / nsh[:, None]], 1)
    wpos = torch.gather(lut, 1, inst.reshape(n, -1)).view(n, h, w)
    nbg = (1 - t).sum((1, 2)).clamp(min=1.0)
    omega = wpos + (1 - t) / nbg[:, None, None]
    logit = out[:, 0]
    p = torch.sigmoid(logit)
    vmask = tgt['valid'].float() if 'valid' in tgt else None        # 0 around ships marked ignore
    if vmask is not None:
        omega = omega * vmask
        p = p * vmask
    sw = scale_weights(progress)
    l_mask = out.new_zeros(())
    l_dice = out.new_zeros(())
    for k, wk in zip(SCALES, sw):
        if wk < 1e-4:
            continue
        if k == 1:
            bce = F.binary_cross_entropy_with_logits(logit, t, reduction='none')
            l_mask = l_mask + wk * (omega * bce).sum() / n
            P, Tt = p, t
        else:
            P = F.avg_pool2d(p[:, None], k)[:, 0].clamp(1e-5, 1 - 1e-5)
            Tt = F.avg_pool2d(t[:, None], k)[:, 0]
            Om = F.avg_pool2d(omega[:, None], k)[:, 0] * (k * k)
            bce = -(Tt * torch.log(P) + (1 - Tt) * torch.log(1 - P))
            ent = -(Tt * torch.log(Tt.clamp(1e-5, 1)) + (1 - Tt) * torch.log((1 - Tt).clamp(1e-5, 1)))    # minimum of the soft BCE
            l_mask = l_mask + wk * (Om * (bce - ent)).sum() / n
        if LOSS_OPT['inst_dice']:
            # per-ship normalised dice: every ship's pixels share the same total weight (as in the pixel term), so a 300-pixel boat
            # counts as much as a 7,000-pixel ship; the sea shares one more unit
            Wd = omega if k == 1 else F.avg_pool2d(omega[:, None], k)[:, 0] * (k * k)
            inter = (Wd * P * Tt).sum((1, 2))
            l_dice = l_dice + wk * (1 - (2 * inter + 1e-3) / ((Wd * P * P).sum((1, 2)) + (Wd * Tt * Tt).sum((1, 2)) + 1e-3)).mean()
        else:
            inter = (P * Tt).sum((1, 2))
            l_dice = l_dice + wk * (1 - (2 * inter + 1.0) / ((P * P).sum((1, 2)) + (Tt * Tt).sum((1, 2)) + 1.0)).mean()
    # centre: Gaussian targets (shrinking), penalty-reduced focal loss on max-pooled maps at the scheduled scales
    sig = centre_sigma_px(progress)
    yy, xx = torch.meshgrid(torch.arange(h, device=out.device, dtype=torch.float32), torch.arange(w, device=out.device, dtype=torch.float32), indexing='ij')
    cen = tgt['cen']
    d2 = (xx[None, None] - cen[:, :, 0, None, None]) ** 2 + (yy[None, None] - cen[:, :, 1, None, None]) ** 2      # [n, S, h, w]
    y = torch.exp(-d2 / (2 * sig * sig)).amax(1)
    inside = ((cen[..., 0] >= 0) & (cen[..., 0] <= w - 1) & (cen[..., 1] >= 0) & (cen[..., 1] <= h - 1)).float()
    # exact peak = 1 at the centre pixel of every centre inside the crop
    ci_, ri_ = cen[..., 0].round().long().clamp(0, w - 1), cen[..., 1].round().long().clamp(0, h - 1)
    for j in range(n):
        for s_ in range(S):
            if inside[j, s_] > 0:
                y[j, ri_[j, s_], ci_[j, s_]] = 1.0
    ncen = inside.sum().clamp(min=1.0)
    pc = torch.sigmoid(out[:, 3])
    if vmask is not None:
        pc = pc * vmask
    l_cen = out.new_zeros(())
    for k, wk in zip(SCALES, sw):
        if wk < 1e-4:
            continue
        if k == 1:
            l, npos = focal(pc, y)
        else:
            l, npos = focal(F.max_pool2d(pc[:, None], k)[:, 0], F.max_pool2d(y[:, None], k)[:, 0])
        l_cen = l_cen + wk * l / npos.clamp(min=1.0)
    # size class on ship pixels, ships weighted equally
    cls = torch.cat([torch.zeros(1, dtype=torch.long, device=out.device), tgt['size']])[inst]
    ce = F.cross_entropy(out[:, 1:3], cls, reduction='none')
    l_size = (wpos * ce).sum() / n
    # distance term: predicted mass far from every ship is penalised in proportion to its distance (gradient without overlap)
    l_dist = ((p * tgt['dist']).sum((1, 2)) / (p.sum((1, 2)) + 50.0)).mean()
    parts = dict(mask=l_mask, dice=l_dice, centre=l_cen, size=l_size, dist=l_dist)
    total = sum(W_LOSS[k] * v for k, v in parts.items())
    if LOSS_OPT['geo'] and 'hd' in tgt:
        # length, width and hull-axis orientation regressed on every ship pixel (per-ship weights wpos): head channels 4, 5, 8, 9
        zero1 = torch.zeros(n, 1, device=out.device)
        hdv = tgt['hd']
        tl = torch.log(tgt['length'].clamp(min=1.0) / L_REF)[None].expand(n, -1)
        tb = torch.log(tgt['beam'].clamp(min=0.5) / B_REF)[None].expand(n, -1)
        tc, ts = hdv[..., 0] ** 2 - hdv[..., 1] ** 2, 2 * hdv[..., 0] * hdv[..., 1]
        l_geo = out.new_zeros(())
        for ch_, tg_ in ((4, tl), (5, tb), (8, tc), (9, ts)):
            tm = torch.gather(torch.cat([zero1, tg_], 1), 1, inst.reshape(n, -1)).view(n, h, w)
            l_geo = l_geo + (wpos * F.smooth_l1_loss(out[:, ch_], tm, reduction='none', beta=0.1)).sum() / n
        parts['geo'] = l_geo
        total = total + W_GEO * l_geo
    return total, parts


# ------------------------------------------------------------------------------------------------ decode / eval
@torch.no_grad()
def infer_frames(model, cdir, frames, out_local, dev, tile=640, stride=453):
    """tiled inference on full frames: returns mask prob, centre heat [len(out_local), n, n] and size logits argmax"""
    ec = I.EasyClip(cdir)
    n = ec.n
    z1, z2 = ec.frames(frames, dev)
    geo = ec.geometry(frames, dev)
    sea = I.sea_level_db(z1)
    gvec = torch.from_numpy(ec.geom_vector()).to(dev)
    starts = sorted(set(list(range(0, n - tile, stride)) + [n - tile]))
    acc = torch.zeros((len(out_local), 3, n, n), device=dev)
    cnt = torch.zeros((1, 1, n, n), device=dev)
    for r0 in starts:
        for c0 in starts:
            x, _ = I.classical_products(z1, z2, geo, sea_db=sea, window=(r0, r0 + tile, c0, c0 + tile))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = model(x, geo['times'], gvec, out_local)
            acc[:, 0, r0:r0 + tile, c0:c0 + tile] += torch.sigmoid(o[:, 0])
            acc[:, 1, r0:r0 + tile, c0:c0 + tile] += torch.sigmoid(o[:, 3])
            acc[:, 2, r0:r0 + tile, c0:c0 + tile] += torch.softmax(o[:, 1:3], 1)[:, 1]
            cnt[:, :, r0:r0 + tile, c0:c0 + tile] += 1
    return acc / cnt, ec


def decode_mask(maskp, ec, mask_thr=0.5, min_px=8):
    """detections from the mask alone: connected components of mask > threshold; centre = probability-weighted centroid"""
    from scipy import ndimage as ndi
    mp = maskp.cpu().numpy()
    lbl, nl = ndi.label(mp >= mask_thr)
    dets = []
    for b, s_ in enumerate(ndi.find_objects(lbl), 1):
        m = lbl[s_] == b
        if m.sum() < min_px:
            continue
        w = mp[s_] * m
        rr, cc = np.nonzero(m)
        r = (rr * w[m]).sum() / w[m].sum() + s_[0].start
        c = (cc * w[m]).sum() / w[m].sum() + s_[1].start
        dets.append(dict(e=float(ec.x0 + c * ec.pix), n=float(ec.y0 - r * ec.pix), score=float(w[m].mean()), ve=0.0, vn=0.0, pos_sd=10.0,
                         vel_var=(16.0, 16.0), mask=(s_[0].start, s_[1].start, m), npx=int(m.sum())))
    return dets


def decode(maskp, heat, ec, heat_thr=0.3, win=41, mask_thr=0.5):
    """detections from the centre heat peaks; mask patch = the connected mask component under / nearest the peak"""
    from scipy import ndimage as ndi
    hm = F.max_pool2d(heat[None, None], win, 1, win // 2)[0, 0]
    pk = torch.nonzero((heat >= hm) & (heat >= heat_thr), as_tuple=False).cpu().numpy()
    hp = heat.cpu().numpy()
    mb = (maskp >= mask_thr).cpu().numpy()
    lbl, nl = ndi.label(mb)
    sl = ndi.find_objects(lbl)
    dets = []
    for r, c in pk:
        d = dict(e=float(ec.x0 + c * ec.pix), n=float(ec.y0 - r * ec.pix), score=float(hp[r, c]), ve=0.0, vn=0.0, pos_sd=10.0, vel_var=(16.0, 16.0))
        lab = lbl[max(r - 8, 0):r + 9, max(c - 8, 0):c + 9]
        ids = np.unique(lab[lab > 0])
        if len(ids):
            b = int(ids[0])
            s_ = sl[b - 1]
            d['mask'] = (s_[0].start, s_[1].start, lbl[s_] == b)
        dets.append(d)
    return dets


@torch.no_grad()
def quick_eval(model, clips, dev, frames=(2, 9, 16), T=6, score_thr=0.3, decoder='centre', cache=None):
    """decoder: 'centre' (heat peaks) or 'mask' (mask blobs). cache: dict reused between the two decoders (one inference)."""
    import evalv3 as EV       # same scoring as evalv2 plus ignore ships
    res = {}
    cache = {} if cache is None else cache
    stats = dict(heat_max=[], mask_max=[])
    for cdir in clips:
        ec0 = I.EasyClip(cdir)
        dets = [[] for _ in range(ec0.nf)]
        for f in frames:
            key = (str(cdir), f)
            if key not in cache:
                t0 = int(np.clip(f - T // 2, 0, ec0.nf - T))
                fr = list(range(t0, t0 + T))
                out, _ = infer_frames(model, cdir, fr, [f - t0], dev)
                cache[key] = (out[0, 0].half().cpu(), out[0, 1].half().cpu())
            mp, hp = cache[key][0].float(), cache[key][1].float()
            stats['heat_max'].append(float(hp.max()))
            stats['mask_max'].append(float(mp.max()))
            dets[f] = decode(mp, hp, ec0, heat_thr=score_thr) if decoder == 'centre' else decode_mask(mp, ec0)
        r = EV.evaluate_clip(cdir, dets, score_thr=score_thr, track=False, grid=(ec0.x0, ec0.y0, ec0.pix, ec0.n, ec0.n))
        r['rows'] = [x for x in r['rows'] if x['frame'] in frames]
        r['false_dets'] = [r['false_dets'][f] for f in frames]
        res[Path(cdir).name] = r
    rows = [x for v in res.values() for x in v['rows']]
    tp = sum(x['hit'] for x in rows)
    fn = len(rows) - tp
    fp = sum(sum(v['false_dets']) for v in res.values()) + sum((x['matched'] and not x['hit']) for x in rows)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    e = [x['err_m'] for x in rows if x['matched']]
    iou = [x['iou'] for x in rows if 'iou' in x]
    return dict(heat_max_median=float(np.median(stats['heat_max'])) if stats['heat_max'] else None,
                mask_max_median=float(np.median(stats['mask_max'])) if stats['mask_max'] else None,
                f1=f1, tp=int(tp), fp=int(fp), fn=int(fn), ship_frames=len(rows), place_med=float(np.median(e)) if e else None,
                matched=float(np.mean([x['matched'] for x in rows])) if rows else None, iou=float(np.mean(iou)) if iou else None,
                empty_false_per_frame=float(np.mean([np.mean(v['false_dets']) for v in res.values() if v['n_ships'] == 0] or [0.0])))


# ------------------------------------------------------------------------------------------------ main
def param_groups(model, wd):
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or n_.endswith('.bias') else decay).append(p)
    return [dict(params=decay, weight_decay=wd), dict(params=no_decay, weight_decay=0.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(WORK_ROOT / 'Dataset/ocean_easy_v1'))
    ap.add_argument('--train-split', default='train')
    ap.add_argument('--val-split', default='val')
    ap.add_argument('--out', required=True)
    ap.add_argument('--minutes', type=float, default=45)
    ap.add_argument('--steps', type=int, default=0, help='stop after this many optimiser steps (0 = by time)')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--accum', type=int, default=2)
    ap.add_argument('--crop', type=int, default=640)
    ap.add_argument('--frames', type=int, default=6)
    ap.add_argument('--n-out', type=int, default=3)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--eval-every-min', type=float, default=10)
    ap.add_argument('--eval-clips', type=int, default=12)
    ap.add_argument('--ckpt-every-min', type=float, default=30)
    ap.add_argument('--grad-every', type=int, default=250)
    ap.add_argument('--off', default='', help='comma list of product groups to switch off (ablation)')
    ap.add_argument('--lr-find', action='store_true')
    ap.add_argument('--no-aug', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--arch', default='P3', choices=['P3', 'P6D'], help='P6D = 4-direction axial attention blocks (model.P6Dv2)')
    ap.add_argument('--resume', default=None)
    ap.add_argument('--init', default=None, help='fine-tune: start from this checkpoint (EMA weights), fresh optimiser and schedule')
    ap.add_argument('--progress0', type=float, default=0.0, help='loss-scale schedule starts at this progress (0.5 = fine scale from the first step)')
    ap.add_argument('--inputs', default='base', choices=['base', 'pooled'], help="'pooled' adds the pooled two-channel phase layers (zero-weight start)")
    ap.add_argument('--geo-head', action='store_true', help='train length / width / heading outputs (head channels 4, 5, 8, 9)')
    ap.add_argument('--inst-dice', action='store_true', help='per-ship normalised dice term')
    ap.add_argument('--mix-root', default=None, help='second dataset root mixed into training (e.g. the easy set)')
    ap.add_argument('--mix-split', default='train')
    ap.add_argument('--mix-frac', type=float, default=0.0)
    ap.add_argument('--no-dash', action='store_true', help='do not start the dashboard bridge for this run')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda'
    # long runs: the in-training quick check is only a health signal (the last checkpoint is the headline), so it runs at most once
    # per hour on two frames per clip instead of three (about 8 % overhead instead of 25 %); checkpoints keep their own interval
    eval_frames = (2, 9, 16)
    if a.minutes > 60 and not a.steps:
        a.eval_every_min = max(a.eval_every_min, 60.0)
        eval_frames = (4, 14)
        a.grad_every = min(a.grad_every, 100)      # per-head gradient norms logged more often
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    train_clips = clip_list(a.root, a.train_split)
    val_clips = clip_list(a.root, a.val_split)
    rngv = np.random.default_rng(1)
    ev_clips = [val_clips[i] for i in sorted(rngv.choice(len(val_clips), min(a.eval_clips, len(val_clips)), replace=False))] if val_clips else []
    I.set_input_set(a.inputs)
    LOSS_OPT.update(geo=bool(a.geo_head), inst_dice=bool(a.inst_dice))
    import model as _M
    _M.set_arch(a.arch)
    model = P3v2(I.GROUP_SLICES).to(dev)
    model.stem.off = set(g for g in a.off.split(',') if g)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(param_groups(model, a.wd), lr=a.lr, betas=(0.9, 0.99))
    resume_ck = None
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck['model_raw'])
        ema.load_state_dict(ck['model'])
        resume_ck = ck
    if a.init:
        ck = torch.load(a.init, map_location=dev)
        cp_, wid_, fresh_ = load_compatible(model, ck['model'])
        ema.load_state_dict(model.state_dict())
        if wid_ or fresh_:
            print('init: %d tensors copied, widened with zero weights %s, fresh %d (%s ...)' % (cp_, wid_, len(fresh_), fresh_[:2]), flush=True)
        print('initialised from %s (step %s)' % (a.init, ck.get('step')), flush=True)
    mix_clips = clip_list(a.mix_root, a.mix_split) if a.mix_root and a.mix_frac > 0 else []
    (out / 'run.json').write_text(json.dumps(dict(args=vars(a), params=n_params(model), train_clips=len(train_clips), val_clips=len(val_clips),
                                                  channels=I.CHANNELS, groups=[g for g, _ in I.GROUPS], loss_weights=W_LOSS, scales_px=SCALES), indent=1))
    if not a.no_dash and not a.lr_find and not out.name.startswith('_'):
        # live dashboard (display only): a separate low-priority process tails this run's logs and checkpoints and writes
        # http://127.0.0.1:8765/dashboard_v2.html?run=<run name> (tools/tracker_v2/dash_bridge.py). Nothing is read back.
        try:
            import subprocess
            flags = getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0) | getattr(subprocess, 'DETACHED_PROCESS', 0)
            lf = open(out / 'dash_bridge.log', 'a')
            subprocess.Popen([sys.executable, '-W', 'ignore', str(Path(__file__).resolve().parent / 'dash_bridge.py'), '--run', str(out),
                              '--eval-frames', str(3 * a.eval_clips)], stdout=lf, stderr=lf, creationflags=flags, close_fds=True)
        except Exception as e:  # noqa: BLE001
            print('dashboard bridge not started:', repr(e), flush=True)
    print('params %.2f M, train clips %d, val clips %d, groups off: %s' % (n_params(model) / 1e6, len(train_clips), len(val_clips), sorted(model.stem.off)), flush=True)
    ds = CropSet(train_clips, a.crop, a.frames, a.n_out, seed=a.seed, mix_clips=mix_clips, mix_frac=a.mix_frac)
    dl = DataLoader(ds, batch_size=None, shuffle=True, num_workers=a.workers, persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers > 0 else None)
    it = iter(dl)
    log = open(out / 'train_log.csv', 'a')
    if log.tell() == 0:
        log.write('step,minutes,lr,total,mask,dice,centre,size,dist,grad_norm,clip_thr,clipped,progress,step_s,data_s,prod_s\n')
    glog = open(out / 'grad_log.csv', 'a')
    if glog.tell() == 0:
        glog.write('step,mask,dice,centre,size,dist\n')
    elog = open(out / 'val_log.csv', 'a')
    if elog.tell() == 0:
        elog.write('step,minutes,weights,f1,tp,fp,fn,ship_frames,matched,place_med,iou,empty_false_per_frame\n')
    t_start = time.time()
    train_s = 0.0
    step = 0
    norms = []
    best_f1 = -1.0
    last_eval = last_ckpt = 0.0
    if resume_ck is not None and 'opt' in resume_ck:
        # exact resume: optimiser state, step count, elapsed training time (drives the LR schedule and the coarse-to-fine stage),
        # gradient-norm history for the clipping threshold, best score and the eval / checkpoint clocks
        opt.load_state_dict(resume_ck['opt'])
        step = int(resume_ck['step'])
        train_s = float(resume_ck['train_s'])
        norms = list(resume_ck.get('norms', []))
        best_f1 = float(resume_ck.get('best_f1', -1.0))
        last_eval, last_ckpt = float(resume_ck.get('last_eval', 0.0)), float(resume_ck.get('last_ckpt', 0.0))
        print('exact resume from %s: step %d, %.2f training minutes done' % (a.resume, step, train_s / 60), flush=True)
    elif resume_ck is not None:
        print('resume from %s: weights only (checkpoint has no optimiser state)' % a.resume, flush=True)
    enc_params = [p for p in model.encoder_parameters() if p.ndim > 1]
    total_steps_guess = a.steps if a.steps else None
    lr_find = a.lr_find
    lf_rows = []
    while True:
        t0 = time.time()
        minutes = train_s / 60
        progress = (step / a.steps) if a.steps else min(1.0, minutes / a.minutes)
        if lr_find:
            lr = 1e-5 * (1e-2 / 1e-5) ** (step / 300)
            progress = 0.0
        else:
            lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.5 * (1 + math.cos(math.pi * progress)) * 0.98 + 0.02)
        for gp in opt.param_groups:
            gp['lr'] = lr
        opt.zero_grad(set_to_none=True)
        parts_acc = {}
        data_s = prod_s = 0.0
        do_grad = (step % a.grad_every == 0) and not lr_find and step > 0
        gn_terms = {}
        for j in range(a.accum):
            td = time.time()
            s = next(it)
            data_s += time.time() - td
            tp_ = time.time()
            x, geo, info = build_inputs(s, dev)
            tgt = dict(inst=s['inst'].to(dev), dist=s['dist'].to(dev), valid=s['valid'].to(dev), hd=s['hd'].to(dev), length=s['length'].to(dev), beam=s['beam'].to(dev), cen=s['cen'].to(dev), area=s['area'].to(dev), vel=s['vel'].to(dev), size=s['size'].to(dev))
            gvec = s['gvec'].to(dev)
            if not a.no_aug:
                x, tgt, gvec = augment(x, tgt, gvec, int(np.random.randint(4)), bool(np.random.randint(2)))
            prod_s += time.time() - tp_
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = model(x, geo['times'], gvec, s['out_local'])
            total, parts = losses(o, tgt, a.progress0 + (1.0 - a.progress0) * progress)
            if do_grad and j == 0:
                for k_, v_ in parts.items():
                    g = torch.autograd.grad(W_LOSS.get(k_, 1.0) * v_, enc_params, retain_graph=True, allow_unused=True)
                    gn_terms[k_] = float(torch.sqrt(sum((x_ ** 2).sum() for x_ in g if x_ is not None)))
            (total / a.accum).backward()
            for k_, v_ in parts.items():
                parts_acc[k_] = parts_acc.get(k_, 0.0) + float(v_) / a.accum
            parts_acc['total'] = parts_acc.get('total', 0.0) + float(total) / a.accum
        gnorm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None)))
        clip_thr = max(5.0, 10.0 * float(np.median(norms[-200:]))) if len(norms) >= 20 else 1e9
        clipped = gnorm > clip_thr
        if not math.isfinite(gnorm):
            print('non-finite gradient at step %d, skipped' % step, flush=True)
            opt.zero_grad(set_to_none=True)
        else:
            if clipped:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_thr)
            opt.step()
            norms.append(gnorm)
            with torch.no_grad():
                dcy = min(a.ema, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(dcy).add_(pm.detach(), alpha=1 - dcy)
        dt = time.time() - t0
        train_s += dt
        step += 1
        log.write('%d,%.3f,%.3e,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.2f,%d,%.3f,%.3f,%.3f,%.3f\n' % (
            step, train_s / 60, lr, parts_acc['total'], parts_acc['mask'], parts_acc['dice'], parts_acc['centre'], parts_acc['size'], parts_acc['dist'],
            gnorm, min(clip_thr, 1e6), int(clipped), progress, dt, data_s, prod_s))
        if gn_terms:
            glog.write('%d,%s\n' % (step, ','.join('%.4f' % gn_terms[k_] for k_ in ('mask', 'dice', 'centre', 'size', 'dist'))))
            glog.flush()
        if step % 20 == 0:
            log.flush()
            print('step %d  %.1f min  lr %.2e  total %.3f mask %.3f dice %.3f centre %.3f size %.3f dist %.3f  |g| %.2f  %.2f s/step (data %.2f prod %.2f)' % (
                step, train_s / 60, lr, parts_acc['total'], parts_acc['mask'], parts_acc['dice'], parts_acc['centre'], parts_acc['size'], parts_acc['dist'], gnorm, dt, data_s, prod_s), flush=True)
        if lr_find:
            lf_rows.append((lr, parts_acc['total']))
            if step >= 300 or not math.isfinite(parts_acc['total']) or parts_acc['total'] > 4 * lf_rows[0][1] + 10:
                arr = np.array(lf_rows)
                sm = np.convolve(arr[:, 1], np.ones(15) / 15, mode='valid')
                lrs = arr[7:7 + len(sm), 0]
                best = lrs[int(np.argmin(sm))]
                np.savetxt(out / 'lr_find.csv', arr, delimiter=',', header='lr,total', comments='')
                print('LR range test: smoothed loss minimum at lr %.2e; suggested lr %.2e (one third of it)' % (best, best / 3), flush=True)
                (out / 'lr_find.json').write_text(json.dumps(dict(lr_at_min=float(best), suggested=float(best / 3), steps=len(arr))))
                return
            continue
        done = (a.steps and step >= a.steps) or (not a.steps and train_s / 60 >= a.minutes)
        if ev_clips and (train_s / 60 - last_eval >= a.eval_every_min or done):
            last_eval = train_s / 60
            te = time.time()
            ema.eval()
            cache = {}
            f1s = {}
            for dec in ('centre', 'mask'):
                r = quick_eval(ema, ev_clips, dev, frames=eval_frames, decoder=dec, cache=cache)
                f1s[dec] = r['f1']
                elog.write('%d,%.2f,ema_%s,%.4f,%d,%d,%d,%d,%s,%s,%s,%.3f\n' % (step, train_s / 60, dec, r['f1'], r['tp'], r['fp'], r['fn'], r['ship_frames'], r['matched'], r['place_med'], r['iou'], r['empty_false_per_frame']))
                elog.flush()
                print('  eval ema / %s decoder @ %.1f min: F1 %.3f (tp %d fp %d fn %d of %d ship-frames), placement median %s m, mask IoU %s, empty-clip false dets per frame %.2f, max heat %.2f, max mask %.2f  [%.0f s]' % (
                    dec, train_s / 60, r['f1'], r['tp'], r['fp'], r['fn'], r['ship_frames'], r['place_med'], r['iou'], r['empty_false_per_frame'], r['heat_max_median'] or 0, r['mask_max_median'] or 0, time.time() - te), flush=True)
            sel = max(f1s.values())                 # checkpoint selection: val detection F1 (the better of the two decoders)
            if sel > best_f1:
                best_f1 = sel
                torch.save(dict(model=ema.state_dict(), model_raw=model.state_dict(), step=step, minutes=train_s / 60, f1=best_f1, f1_by_decoder=f1s, off=sorted(model.stem.off), inputs=I.INPUT_SET[0], arch=a.arch, loss_opt=dict(LOSS_OPT)), out / 'best.pt')
        if train_s / 60 - last_ckpt >= a.ckpt_every_min or done:
            last_ckpt = train_s / 60
            tmp_ck = out / 'last.tmp.pt'
            torch.save(dict(model=ema.state_dict(), model_raw=model.state_dict(), step=step, minutes=train_s / 60, off=sorted(model.stem.off), inputs=I.INPUT_SET[0], arch=a.arch, loss_opt=dict(LOSS_OPT), opt=opt.state_dict(),
                            train_s=train_s, norms=norms[-200:], best_f1=best_f1, last_eval=last_eval, last_ckpt=last_ckpt), tmp_ck)
            tmp_ck.replace(out / 'last.pt')          # written whole or not at all (a reboot during the save must not leave a broken checkpoint)
        if done:
            break
    (out / 'done.json').write_text(json.dumps(dict(steps=step, train_minutes=train_s / 60, wall_minutes=(time.time() - t_start) / 60, best_f1=best_f1,
                                                   clip_fraction=float(np.mean([1 if x > max(5.0, 10 * np.median(norms)) else 0 for x in norms])) if norms else None,
                                                   median_grad_norm=float(np.median(norms)) if norms else None)))
    print('done: %d steps, best val F1 %.3f' % (step, best_f1), flush=True)


if __name__ == '__main__':
    main()
