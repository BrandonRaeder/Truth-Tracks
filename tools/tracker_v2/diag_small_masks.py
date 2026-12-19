"""MIT. Diagnosis (CPU, read-only): why are the predicted masks of small ships too large?
Uses cached network outputs (cache_preds.py: mask / heat / size as uint8, all 19 frames) and labels / truth for analysis.

Two candidate causes:
 (a) size habit: the mask head was trained on 60-200 m ships and draws a blob of that size for everything;
 (b) position hedging: for a small, low-margin ship the two-channel phase is noisy, the true position along the shift (iso-range)
     direction is uncertain, and the mask spreads along that direction.
Measured per ship-frame (frames 0, 3, ... 18): blob length / width along its principal axes, alignment of the long axis with the hull
heading and with the shift direction, relation to detection margin / channel coherence over the signature / noise level, IoU against
the mask threshold, IoU of the high-probability core, and IoU of a footprint of the TRUE size drawn at the predicted centroid
(upper bound for a size-aware decode).

    python diag_small_masks.py --root $TT_WORK_ROOT/Dataset/ocean_real_v1 --split val --cache <pred_cache>/<tag>
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import targets as TG  # noqa: E402

THRS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
CLS = ['boats 15-40 m', 'medium 40-100 m', 'large 100-200 m', 'very large > 200 m']


def cls_of(L):
    return CLS[int(np.searchsorted([40, 100, 200], L, side='right'))]


def blob_at(prob, thr, cr, cc, max_px):
    lbl, nl = ndi.label(prob >= thr)
    if nl == 0:
        return None
    best = None
    for b, sl in enumerate(ndi.find_objects(lbl), 1):
        m = lbl[sl] == b
        if m.sum() < 4:
            continue
        ri, ci = np.nonzero(m)
        d = math.hypot(ri.mean() + sl[0].start - cr, ci.mean() + sl[1].start - cc)
        if d <= max_px and (best is None or d < best[0]):
            best = (d, b)
    return None if best is None else (lbl == best[1])


def axes(m, pix):
    ri, ci = np.nonzero(m)
    P = np.stack([ci * pix, -ri * pix], 1).astype(np.float64)          # east, north
    c = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - c).T) + 1e-9 * np.eye(2))
    long_ax = v[:, 1]
    pl, ps = (P - c) @ long_ax, (P - c) @ v[:, 0]
    return c, long_ax, float(pl.max() - pl.min() + pix), float(ps.max() - ps.min() + pix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--split', default='val')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    rows = []
    for c in sorted((Path(a.root) / a.split / 'clips').glob('c*')):
        npz = Path(a.cache) / a.split / (c.name + '.npz')
        if not npz.is_file():
            continue
        lab = json.loads((c / 'labels/labels.json').read_text())
        if not lab['ships']:
            continue
        tru = json.loads((c / 'truth/truth.json').read_text())
        meta = json.loads((c / 'sar/sar_meta.json').read_text())
        g = meta['grid']
        pix, x0, y0, n = g['pixel_m'], g['x_east_m'][0], g['y_north_m'][0], g['shape'][0]
        z = np.load(npz)
        mask8 = z['mask']
        ch = [np.load(c / 'sar' / ('ch%d.npy' % k), mmap_mode='r') for k in (1, 2)]
        L2 = TG.Labels(c)
        for k in range(0, 19, 3):
            ships = L2.frame(k)
            prob_full = mask8[k]
            iso = np.array(meta['frames'][k]['iso_range_en'])
            for s, L_, T_ in zip(ships, lab['ships'], tru['ships']):
                if L_.get('ignore'):
                    continue
                tf = T_['frames'][k]
                cc, cr = (s['centre'][0] - x0) / pix, (y0 - s['centre'][1]) / pix
                H = int(max(200, 1.2 * s['length'] / pix))
                r0, r1, c0, c1 = int(max(cr - H, 0)), int(min(cr + H, n)), int(max(cc - H, 0)), int(min(cc + H, n))
                prob = prob_full[r0:r1, c0:c1].astype(np.float32) / 255.0
                gm = TG.instance_mask([s], x0, y0, pix, n, n, (r0, r1, c0, c1)) > 0
                hd = np.array([math.sin(math.radians(s['heading_deg'])), math.cos(math.radians(s['heading_deg']))])
                hit_px = max(10.0, 0.25 * s['length']) / pix
                rec = dict(clip=c.name, ship=s['id'], frame=k, cls=cls_of(s['length']), L=s['length'], B=s['beam'], speed=float(np.hypot(*s['vel'])),
                           margin=float(T_['detectability']['margin_db'][k]), nesz=meta['radar'].get('nesz_db'), shift=float(np.hypot(*tf['shift_en_m'])),
                           ang_head_shift=float(abs(hd @ iso)))
                # channel coherence over the signature window (ATI quality for this ship), 9x9 box
                sig = np.array(tf['signature_enu_m']['ch1'])
                sc_, sr_ = int((sig[0] - x0) / pix), int((y0 - sig[1]) / pix)
                hw = int(max(12, 0.5 * s['length'] / pix))
                a0, a1, b0, b1 = max(sr_ - hw, 0), min(sr_ + hw, n), max(sc_ - hw, 0), min(sc_ + hw, n)
                if a1 - a0 > 4 and b1 - b0 > 4:
                    z1 = np.asarray(ch[0][k, a0:a1, b0:b1]).astype(np.float32)
                    z2 = np.asarray(ch[1][k, a0:a1, b0:b1]).astype(np.float32)
                    z1, z2 = z1[..., 0] + 1j * z1[..., 1], z2[..., 0] + 1j * z2[..., 1]
                    p = np.abs(z1) ** 2
                    sel = p >= np.quantile(p, 0.9)                       # the brightest tenth = the ship's own returns
                    rec['coh'] = float(abs((z1[sel] * np.conj(z2[sel])).sum()) / math.sqrt((np.abs(z1[sel]) ** 2).sum() * (np.abs(z2[sel]) ** 2).sum() + 1e-30))
                    ph = np.angle(z1[sel] * np.conj(z2[sel]) * np.exp(-1j * np.angle((z1[sel] * np.conj(z2[sel])).sum())))
                    rec['phase_sd_rad'] = float(np.sqrt(np.average(ph ** 2, weights=p[sel])))
                m = blob_at(prob, 0.5, cr - r0, cc - c0, hit_px)
                rec['found'] = m is not None
                if m is not None:
                    cen, la, bl, bw = axes(m, pix)
                    rec.update(blob_len=bl, blob_wid=bw, len_ratio=bl / s['length'], wid_ratio=bw / s['beam'], area_ratio=float(m.sum() / max(gm.sum(), 1)),
                               cos_head=float(abs(la @ hd)), cos_shift=float(abs(la @ iso)), iou=float((m & gm).sum() / (m | gm).sum()),
                               elong=bl / max(bw, pix))
                    for t in THRS:
                        mt = blob_at(prob, t, cr - r0, cc - c0, hit_px)
                        rec['iou_%.2f' % t] = float((mt & gm).sum() / (mt | gm).sum()) if mt is not None else 0.0
                    # footprint of the TRUE size (rectangle L x B) at the predicted centroid, oriented along the blob's long axis / the true heading
                    ri, ci = np.nonzero(m)
                    pr, pc = ri.mean(), ci.mean()
                    rr, cq = np.mgrid[0:m.shape[0], 0:m.shape[1]]
                    de, dn = (cq - pc) * pix, -(rr - pr) * pix
                    for nm, ax in (('blob_axis', la), ('true_heading', hd)):
                        al, ac = de * ax[0] + dn * ax[1], -de * ax[1] + dn * ax[0]
                        rm = (np.abs(al) <= s['length'] / 2) & (np.abs(ac) <= s['beam'] / 2)
                        rec['iou_true_size_' + nm] = float((rm & gm).sum() / max((rm | gm).sum(), 1))
                    rec['p_core_frac'] = float((prob[m] >= 0.9).mean())
                rows.append(rec)
    print('%d ship-frames (%s, frames 0, 3, .. 18), cache %s' % (len(rows), a.split, Path(a.cache).name))
    med = lambda v: float(np.median(v)) if len(v) else float('nan')
    print('\n1. SIZE AND SHAPE of the predicted blob (found ship-frames; medians)')
    print('%-20s %5s %6s | true L x B   | blob len x wid | len ratio | wid ratio | area ratio | IoU' % ('class', 'n', 'found'))
    for k in CLS:
        q = [r for r in rows if r['cls'] == k]
        f = [r for r in q if r['found']]
        if q:
            print('%-20s %5d %6.2f | %5.0f x %4.0f m | %5.0f x %4.0f m | %9.2f | %9.2f | %10.2f | %.2f' % (
                k, len(q), len(f) / len(q), med([r['L'] for r in f]), med([r['B'] for r in f]), med([r['blob_len'] for r in f]), med([r['blob_wid'] for r in f]),
                med([r['len_ratio'] for r in f]), med([r['wid_ratio'] for r in f]), med([r['area_ratio'] for r in f]), med([r['iou'] for r in f])))
    print('\n2. ORIENTATION of the blob long axis (only ship-frames where heading and shift direction differ by more than 45 deg and the blob is elongated > 1.3)')
    for k in CLS:
        f = [r for r in rows if r['cls'] == k and r['found'] and r['ang_head_shift'] < 0.707 and r['elong'] > 1.3]
        if f:
            ch_, cs_ = np.array([r['cos_head'] for r in f]), np.array([r['cos_shift'] for r in f])
            print('%-20s n %4d | |cos| with heading median %.2f | with shift direction median %.2f | closer to the heading in %.0f %% of ship-frames' % (
                k, len(f), np.median(ch_), np.median(cs_), 100 * np.mean(ch_ > cs_)))
    print('\n3. DOES THE BLOB GROW WHEN THE EVIDENCE IS WEAK? Spearman correlation of length ratio / area ratio with margin, coherence, phase scatter, noise (found ship-frames)')
    for k in CLS[:3]:
        f = [r for r in rows if r['cls'] == k and r['found'] and 'coh' in r]
        if len(f) > 12:
            out = []
            for key in ('margin', 'coh', 'phase_sd_rad', 'nesz', 'shift'):
                r1 = spearmanr([r[key] for r in f], [r['len_ratio'] for r in f])[0]
                r2 = spearmanr([r[key] for r in f], [r['area_ratio'] for r in f])[0]
                out.append('%s %+.2f / %+.2f' % (key, r1, r2))
            print('%-20s n %4d | %s | coherence median %.3f, phase scatter median %.3f rad' % (k, len(f), ' | '.join(out), med([r['coh'] for r in f]), med([r['phase_sd_rad'] for r in f])))
    b = [r for r in rows if r['cls'] == CLS[0] and r['found']]
    for nm, sel in (('boats, lower-margin half', lambda r, t=med([r['margin'] for r in b]): r['margin'] <= t), ('boats, higher-margin half', lambda r, t=med([r['margin'] for r in b]): r['margin'] > t),
                    ('boats + medium, anchored (< 1 m/s)', None), ('boats + medium, moving', None)):
        if sel is None:
            q = [r for r in rows if r['cls'] in CLS[:2] and r['found'] and ((r['speed'] < 1) == ('anchored' in nm))]
        else:
            q = [r for r in b if sel(r)]
        if q:
            print('   %-36s n %4d | len ratio %.2f | wid ratio %.2f | area ratio %.2f | IoU %.2f | margin %.0f dB' % (nm, len(q), med([r['len_ratio'] for r in q]), med([r['wid_ratio'] for r in q]),
                                                                                                           med([r['area_ratio'] for r in q]), med([r['iou'] for r in q]), med([r['margin'] for r in q])))
    print('\n4. MASK THRESHOLD: mean IoU of found ship-frames against the threshold; share of blob pixels with p >= 0.9')
    print('%-20s ' % 'class' + ' '.join('%6.2f' % t for t in THRS) + ' | core share | true-size box at blob centre: blob axis / true heading')
    for k in CLS:
        f = [r for r in rows if r['cls'] == k and r['found']]
        if f:
            print('%-20s ' % k + ' '.join('%6.2f' % np.mean([r['iou_%.2f' % t] for r in f]) for t in THRS) + ' | %10.2f | %.2f / %.2f' % (
                np.mean([r['p_core_frac'] for r in f]), np.mean([r['iou_true_size_blob_axis'] for r in f]), np.mean([r['iou_true_size_true_heading'] for r in f])))
    if a.out:
        Path(a.out).write_text(json.dumps(rows))


if __name__ == '__main__':
    main()
