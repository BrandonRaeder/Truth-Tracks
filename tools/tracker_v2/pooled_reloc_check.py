"""MIT. Data-only check for the pooled two-channel phase layers (CPU, read-only).
For every scored val ship (frames 0, 3, .. 18): take the bright pixels of its signature (>= sea level + 10 dB inside the truth
signature window; truth is used ONLY to select which pixels belong to which ship for this analysis), estimate the line-of-sight speed
from the interferogram ch1 * conj(ch2) averaged over a fixed square window of w pixels (power weighted, as a sum of the interferogram
is), relocate each pixel by -K * v, and measure along the shift (iso-range) direction:
   scatter  = power-weighted standard deviation of the relocated pixels about their centroid (how smeared the relocated power is)
   centre   = |relocated power centroid - true footprint centre| along the shift direction
w = 5 is the current fixed layer. 'whole signature' pools one phase over all the ship's bright pixels (upper bound, needs to know
the signature extent, so it is not a fixed layer).
    python pooled_reloc_check.py --root $TT_WORK_ROOT/Dataset/ocean_real_v1 --split val
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

WINS = [5, 11, 21, 41]
CLS = ['boats 15-40 m', 'medium 40-100 m', 'large 100-200 m', 'very large > 200 m']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--split', default='val')
    a = ap.parse_args()
    rows = []
    for c in sorted((Path(a.root) / a.split / 'clips').glob('c*')):
        lab = json.loads((c / 'labels/labels.json').read_text())
        if not lab['ships'] or not (c / 'sar/ch1.npy').is_file():
            continue
        tru = json.loads((c / 'truth/truth.json').read_text())
        meta = json.loads((c / 'sar/sar_meta.json').read_text())
        g = meta['grid']
        pix, x0, y0, n = g['pixel_m'], g['x_east_m'][0], g['y_north_m'][0], g['shape'][0]
        rate = meta['channels']['ati_phase_rad_per_mps_los']
        ch = [np.load(c / 'sar' / ('ch%d.npy' % k), mmap_mode='r') for k in (1, 2)]
        for k in range(0, 19, 3):
            fr = meta['frames'][k]
            K = np.array(fr['shift_en_m_per_mps_los'])
            u, iso = np.array(fr['ground_look_en']), np.array(fr['iso_range_en'])
            sea = None
            for L_, T_ in zip(lab['ships'], tru['ships']):
                if L_.get('ignore'):
                    continue
                tf, lf = T_['frames'][k], L_['frames'][k]
                w = tf['signature_window']
                sig = np.array(tf['signature_enu_m']['ch1'])
                R = int((math.hypot(w['half_range_m'], w['half_iso_m']) + 45.0) / pix)
                sc_, sr_ = int(round((sig[0] - x0) / pix)), int(round((y0 - sig[1]) / pix))
                r0, r1, c0, c1 = max(sr_ - R, 0), min(sr_ + R, n), max(sc_ - R, 0), min(sc_ + R, n)
                if r1 - r0 < 20 or c1 - c0 < 20:
                    continue
                z1 = np.asarray(ch[0][k, r0:r1, c0:c1]).astype(np.float32)
                z2 = np.asarray(ch[1][k, r0:r1, c0:c1]).astype(np.float32)
                z1, z2 = z1[..., 0] + 1j * z1[..., 1], z2[..., 0] + 1j * z2[..., 1]
                p = np.abs(z1) ** 2
                if sea is None:
                    sub = np.asarray(ch[0][k, ::16, ::16]).astype(np.float32)
                    sea = float(np.median(sub[..., 0] ** 2 + sub[..., 1] ** 2) / math.log(2))
                E = x0 + (np.arange(c0, c1)) * pix
                N = y0 - (np.arange(r0, r1)) * pix
                EE, NN = np.meshgrid(E, N)
                de, dn = EE - sig[0], NN - sig[1]
                du, da = de * u[0] + dn * u[1] - w['centre_offset_range_m'], de * iso[0] + dn * iso[1] - w['centre_offset_iso_m']
                sel = (np.abs(du) <= w['half_range_m']) & (np.abs(da) <= w['half_iso_m']) & (p >= sea * 10.0)
                if sel.sum() < 3:
                    continue
                ifg = z1 * np.conj(z2)
                cen = np.array(lf['centre_enu_m'][:2])
                wgt = p[sel]
                rec = dict(clip=c.name, ship=L_['id'], frame=k, L=L_['length_m'], cls=CLS[int(np.searchsorted([40, 100, 200], L_['length_m'], side='right'))],
                           npix=int(sel.sum()), v_true=tf['v_los_mps'], margin=float(T_['detectability']['margin_db'][k]))

                def measure(vmap):
                    v = vmap[sel] if isinstance(vmap, np.ndarray) else np.full(sel.sum(), vmap)
                    re_, rn_ = EE[sel] - K[0] * v, NN[sel] - K[1] * v
                    al = (re_ - cen[0]) * iso[0] + (rn_ - cen[1]) * iso[1]
                    m = np.average(al, weights=wgt)
                    return float(np.sqrt(np.average((al - m) ** 2, weights=wgt))), float(abs(m)), float(np.average(np.abs(v - tf['v_los_mps']), weights=wgt))
                for wn in WINS:
                    s = uniform_filter(ifg.real, wn) + 1j * uniform_filter(ifg.imag, wn)
                    rec['w%d' % wn] = measure(-np.angle(s) / rate)
                rec['whole'] = measure(float(-np.angle(ifg[sel].sum()) / rate))
                rec['truth_v'] = measure(float(tf['v_los_mps']))
                rows.append(rec)
    print('%d ship-frames on %s; per class: median of [scatter along the shift direction m | centre error along the shift direction m | mean |v - v_true| m/s]' % (len(rows), a.split))
    keys = ['w%d' % w for w in WINS] + ['whole', 'truth_v']
    print('%-20s %5s %6s  ' % ('class', 'n', 'pixels') + '  '.join('%-22s' % ({'whole': 'whole signature', 'truth_v': 'true speed (floor)'}.get(k, 'window %s px%s' % (k[1:], ' (now)' if k == 'w5' else ''))) for k in keys))
    for cl in CLS:
        q = [r for r in rows if r['cls'] == cl]
        if q:
            print('%-20s %5d %6.0f  ' % (cl, len(q), np.median([r['npix'] for r in q])) + '  '.join('%5.1f | %5.1f | %4.2f   ' % tuple(np.median([r[k][j] for r in q]) for j in range(3)) for k in keys))
    b = [r for r in rows if r['cls'] == CLS[0]]
    if b:
        t = np.median([r['margin'] for r in b])
        for nm, q in (('boats, lower-margin half', [r for r in b if r['margin'] <= t]), ('boats, higher-margin half', [r for r in b if r['margin'] > t])):
            print('%-26s %5d  ' % (nm, len(q)) + '  '.join('%5.1f | %5.1f | %4.2f   ' % tuple(np.median([r[k][j] for r in q]) for j in range(3)) for k in keys))
    Path('$TT_WORK_ROOT/Runs/real_dual_v1/pooled_reloc_check_%s.json' % a.split).write_text(json.dumps(rows))


if __name__ == '__main__':
    main()
