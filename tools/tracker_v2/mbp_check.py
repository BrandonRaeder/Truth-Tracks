"""MIT. Feasibility check for the mBP ablation: can a FIXED moving-target focus filter, applied to the stored complex frames only,
sharpen a fast ship? CPU only, read-only. Truth is used here ONLY to pick test ships and to compare the best hypothesis with the true
velocity; the filter itself uses the complex frame and sar_meta geometry.

Model (1 s CPI, spotlight back-projection image, ground plane):
  slow time <-> azimuth spatial frequency:  t = f_a * lambda * R / (2 * V_perp)           (f_a: cycles/m along the iso-range direction)
  along-track target speed v_a  -> quadratic phase   phi_a = pi * lambda * R * (v_a / V_perp) * f_a^2      (defocus)
  line-of-sight speed v_los     -> range walk        phi_r = 2 pi * f_u * (v_los / cos(graze)) * t(f_a)    (f_u: ground-range frequency)
A hypothesis (v_a, v_los) multiplies the 2-D spectrum of the frame by exp(-j * (sa * phi_a + sr * phi_r)); the signs sa, sr are found
from the data here (scan both) and then fixed.

    python mbp_check.py --root $TT_WORK_ROOT/Dataset/ocean_real_v1 --split val --min-speed 8 --max-ships 12
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def crop_frame(c, k, cen_px, half):
    ch = np.load(c / 'sar/ch1.npy', mmap_mode='r')
    n = ch.shape[1]
    r0 = int(np.clip(round(cen_px[1]) - half, 0, n - 2 * half))
    c0 = int(np.clip(round(cen_px[0]) - half, 0, n - 2 * half))
    a = np.asarray(ch[k, r0:r0 + 2 * half, c0:c0 + 2 * half]).astype(np.float32)
    return a[..., 0] + 1j * a[..., 1], r0, c0


def sharp(z, m):
    p = np.abs(z[m]) ** 2
    return float((p ** 2).sum() / (p.sum() ** 2 + 1e-30) * m.sum()), float(p.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--split', default='val')
    ap.add_argument('--min-speed', type=float, default=8.0)
    ap.add_argument('--max-ships', type=int, default=12)
    ap.add_argument('--half', type=int, default=384)
    a = ap.parse_args()
    cands = []
    for c in sorted((Path(a.root) / a.split / 'clips').glob('c*')):
        if not (c / 'sar/ch1.npy').is_file():
            continue
        lab = json.loads((c / 'labels/labels.json').read_text())
        tru = json.loads((c / 'truth/truth.json').read_text())
        for L_, T_ in zip(lab['ships'], tru['ships']):
            v = np.array(L_['frames'][9]['velocity_enu_mps'][:2])
            if np.hypot(*v) >= a.min_speed and not L_.get('ignore'):
                cands.append((c, L_, T_))
    print('%d ships at >= %.0f m/s in %s; testing %d' % (len(cands), a.min_speed, a.split, min(len(cands), a.max_ships)))
    step = max(1, len(cands) // a.max_ships)
    va_grid = np.arange(-14.0, 14.01, 1.0)
    rows = []
    for c, L_, T_ in cands[::step][:a.max_ships]:
        meta = json.loads((c / 'sar/sar_meta.json').read_text())
        k = 9
        fr = meta['frames'][k]
        pix = meta['grid']['pixel_m']
        x0, y0 = meta['grid']['x_east_m'][0], meta['grid']['y_north_m'][0]
        lam = meta['radar']['wavelength_m']
        R = fr['slant_range_m']
        gr = math.radians(fr['graze_deg'])
        u, ai = np.array(fr['ground_look_en']), np.array(fr['iso_range_en'])
        vp = np.array(fr['platform_velocity_enu_mps'])
        los = np.array(fr['look_enu'])
        vperp = float(np.linalg.norm(vp - (vp @ los) * los))
        tf = T_['frames'][k]
        sig = np.array(tf['signature_enu_m']['ch1'])
        z, r0, c0 = crop_frame(c, k, ((sig[0] - x0) / pix, (y0 - sig[1]) / pix), a.half)
        n = z.shape[0]
        # signature window mask (truth, used only to measure sharpness on the ship's own signature)
        cor = np.array(tf['signature_window']['corners_enu_m'])
        cols = (np.arange(n) + c0) * pix + x0
        rws = y0 - (np.arange(n) + r0) * pix
        E, N = np.meshgrid(cols, rws)
        d = np.stack([E - sig[0], N - sig[1]], -1)
        w = tf['signature_window']
        du, da = d @ u - w['centre_offset_range_m'], d @ ai - w['centre_offset_iso_m']
        m = (np.abs(du) <= w['half_range_m'] + 15) & (np.abs(da) <= w['half_iso_m'] + 40)
        fx = np.fft.fftfreq(n, pix)[None, :]                 # east, cycles/m
        fy = -np.fft.fftfreq(n, pix)[:, None]                # north (row index increases southward)
        f_a = fx * ai[0] + fy * ai[1]
        f_u = fx * u[0] + fy * u[1]
        t_of = f_a * lam * R / (2 * vperp)
        Z = np.fft.fft2(z)
        v = np.array(L_['frames'][k]['velocity_enu_mps'][:2])
        vp_g = vp[:2] / np.linalg.norm(vp[:2])
        v_along, v_iso = float(v @ vp_g), float(v @ ai)
        v_los = float(tf['v_los_mps'])
        s0, p0 = sharp(z, m)
        best = None
        for sr in (0, 1, -1):                                 # range-walk term off / either sign (true v_los used only to test the model)
            Zr = Z * np.exp(-1j * sr * 2 * np.pi * f_u * (v_los / math.cos(gr)) * t_of) if sr else Z
            for va in va_grid:
                zz = np.fft.ifft2(Zr * np.exp(-1j * np.pi * lam * R * (va / vperp) * f_a ** 2))
                s, p = sharp(zz, m)
                if best is None or s > best[0]:
                    best = (s, p, va, sr)
        # focus-only scan (no range-walk term) for the report
        fo = [sharp(np.fft.ifft2(Z * np.exp(-1j * np.pi * lam * R * (va / vperp) * f_a ** 2)), m) for va in va_grid]
        j = int(np.argmax([f[0] for f in fo]))
        rows.append(dict(clip=c.name, ship=L_['id'], model=L_['model'], L=L_['length_m'], speed=float(np.hypot(*v)), v_along=v_along, v_iso=v_iso, v_los=v_los,
                         sharp0=s0, peak0=p0, va_focus=float(va_grid[j]), gain_focus=fo[j][0] / s0, peak_gain_focus_db=10 * math.log10(fo[j][1] / p0),
                         va_best=float(best[2]), sr_best=int(best[3]), gain_best=best[0] / s0, peak_gain_best_db=10 * math.log10(best[1] / p0)))
        r = rows[-1]
        print('%s %s %-22s L %3.0f | v %.1f m/s: along-track %+5.1f, iso-range %+5.1f, LOS %+5.1f | focus-only: best hypothesis %+5.1f m/s, sharpness x%.2f, peak %+.1f dB | '
              'with range walk (sign %+d): best %+5.1f m/s, sharpness x%.2f, peak %+.1f dB' % (
                  r['clip'], r['ship'], r['model'], r['L'], r['speed'], r['v_along'], r['v_iso'], r['v_los'], r['va_focus'], r['gain_focus'], r['peak_gain_focus_db'],
                  r['sr_best'], r['va_best'], r['gain_best'], r['peak_gain_best_db']), flush=True)
    if len(rows) >= 4:
        A = np.array([[r['v_along'], r['v_iso'], r['va_focus'], r['va_best']] for r in rows])
        print('correlation of the best focus hypothesis with the true along-track speed: %+.2f (platform-track projection), %+.2f (iso-range projection); '
              'with range walk: %+.2f / %+.2f' % (np.corrcoef(A[:, 0], A[:, 2])[0, 1], np.corrcoef(A[:, 1], A[:, 2])[0, 1], np.corrcoef(A[:, 0], A[:, 3])[0, 1], np.corrcoef(A[:, 1], A[:, 3])[0, 1]))
        print('median sharpness gain: focus only x%.2f, with range walk x%.2f | median peak gain %+.1f dB / %+.1f dB | range-walk sign chosen: %s' % (
            np.median([r['gain_focus'] for r in rows]), np.median([r['gain_best'] for r in rows]), np.median([r['peak_gain_focus_db'] for r in rows]),
            np.median([r['peak_gain_best_db'] for r in rows]), [r['sr_best'] for r in rows]))
    Path(a.root).joinpath('..').resolve()
    out = Path('$TT_WORK_ROOT/Runs/real_dual_v1/mbp_check_%s.json' % a.split)
    out.write_text(json.dumps(rows, indent=1))
    print('written', out)


if __name__ == '__main__':
    main()
