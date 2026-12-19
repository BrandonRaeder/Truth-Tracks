"""MIT. tracker_v2 fixed classical input layers for the dual-channel ocean set (ocean_easy_v1).

NO LABEL CONTAMINATION BY CONSTRUCTION: everything in this file reads ONLY <clip>/sar/ch1.npy, <clip>/sar/ch2.npy and
<clip>/sar/sar_meta.json (scene-level radar and geometry data, no per-ship keys). It never opens labels/ or truth/.
The products are fixed formulas (no learned weights, same constants for every scene, no per-target processing).

Products (per frame; channel order in CHANNELS):
 1 mag      channel-1 magnitude, dB over the clip's sea level (median dB of the frames, image only), / 10, no ceiling
 2 ati      cos, sin of the multilooked ATI phase (5x5 boxcar of ch1 * conj(ch2)) and the interferometric coherence
 3 dpca     |ch1 - ch2| in dB over the sea level, / 10
 4 shift    line-of-sight speed from the ATI phase (m/s, / 5) and the image shift it implies, east and north (m, / 100)
 5 reloc    relocated power: every gated pixel's power moved back by its own shift (bilinear forward splat), log10(1 + P / sea)
 6 cfar     local contrast: power over the 81 px boxcar mean of the power clipped at 4 x sea level, dB / 10
 7 sublook  coherence between two azimuth sub-looks of the complex frame (5x5)
 8 time     coherence with the neighbouring frame at lag 1 and lag 2 (5x5) and dB change against the temporal median, / 10
 9 geom     planes: radar look unit vector (E, N, U) and image shift per m/s of line-of-sight speed (E, N, / 100)
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

GROUPS = [('mag', ['mag_db']), ('ati', ['ati_cos', 'ati_sin', 'ati_coh']), ('dpca', ['dpca_db']),
          ('shift', ['v_los', 'shift_e', 'shift_n']), ('reloc', ['reloc_pow']), ('cfar', ['cfar_db']), ('sublook', ['sublook_coh']),
          ('time', ['coh_lag1', 'coh_lag2', 'change_db']), ('geom', ['look_e', 'look_n', 'look_u', 'k_e', 'k_n'])]
CHANNELS = [c for _, cs in GROUPS for c in cs]
GROUP_SLICES = {}
_i = 0
for _g, _cs in GROUPS:
    GROUP_SLICES[_g] = (_i, _i + len(_cs))
    _i += len(_cs)
# Optional input set 'pooled' (off by default; set_input_set('pooled')): the interferogram ch1 * conj(ch2) averaged over larger FIXED
# windows, giving a smoother line-of-sight speed field and the power relocated with it. Windows are constants, never chosen per scene.
POOL_WINS = (11, 21)
INPUT_SET = ['base']
_BASE_GROUPS = list(GROUPS)


def set_input_set(name):
    """'base' (19 channels, 9 groups) or 'pooled' (base + group 'pool': v_los, relocated power and coherence per pooled window)"""
    global GROUPS, CHANNELS, GROUP_SLICES
    assert name in ('base', 'pooled'), name
    GROUPS = list(_BASE_GROUPS)
    if name == 'pooled':
        GROUPS.append(('pool', [c for w in POOL_WINS for c in ('v_los_w%d' % w, 'reloc_pow_w%d' % w, 'ati_coh_w%d' % w)]))
    CHANNELS = [c for _, cs in GROUPS for c in cs]
    GROUP_SLICES = {}
    i = 0
    for g, cs in GROUPS:
        GROUP_SLICES[g] = (i, i + len(cs))
        i += len(cs)
    INPUT_SET[0] = name


# fixed constants (never tuned per scene)
BOX = 5                    # multilook boxcar (pixels)
GATE_DB = 10.0             # relocation gate: channel-1 magnitude at least this far over the sea level ...
GATE_COH = 0.8             # ... and interferometric coherence at least this
CFAR_OUT = 81
DEMOD_SIGN = -1.0          # sign of the range-carrier removal before the sub-look split (set from the pilot, see sublook_sign_test)


class EasyClip:
    """Input-side view of one clip: the two complex channels and sar_meta.json. Nothing else is read."""

    def __init__(self, clip_dir):
        self.dir = Path(clip_dir)
        self.meta = json.loads((self.dir / 'sar' / 'sar_meta.json').read_text())
        self.ch = [np.load(self.dir / 'sar' / 'ch1.npy', mmap_mode='r'), np.load(self.dir / 'sar' / 'ch2.npy', mmap_mode='r')]
        g = self.meta['grid']
        self.n = g['shape'][0]
        self.pix = g['pixel_m']
        self.x0, self.y0 = g['x_east_m'][0], g['y_north_m'][0]
        self.nf = self.meta['n_frames']
        self.times = np.array([f['t_center_s'] for f in self.meta['frames']], np.float32)

    def frames(self, idx, device='cpu', window=None):
        """complex64 tensors z1, z2 [T, H, W] for the frame indices idx; window = (r0, r1, c0, c1) optional"""
        out = []
        for a in self.ch:
            if window is None:
                x = np.stack([a[k] for k in idx])
            else:
                r0, r1, c0, c1 = window
                x = np.stack([a[k, r0:r1, c0:c1] for k in idx])
            t = torch.from_numpy(np.ascontiguousarray(x)).to(device).float()
            out.append(torch.complex(t[..., 0], t[..., 1]))
        return out

    def geometry(self, idx, device='cpu'):
        fr = [self.meta['frames'][k] for k in idx]
        ch = self.meta['channels']
        return dict(rate=float(ch['ati_phase_rad_per_mps_los']), wavelength=float(self.meta['radar']['wavelength_m']),
                    pix=self.pix, x0=self.x0, y0=self.y0,
                    K=torch.tensor([f['shift_en_m_per_mps_los'] for f in fr], dtype=torch.float32, device=device),
                    look=torch.tensor([f['look_enu'] for f in fr], dtype=torch.float32, device=device),
                    iso=torch.tensor([f['iso_range_en'] for f in fr], dtype=torch.float32, device=device),
                    pc1=torch.tensor([f['phase_centre_1_enu_m'] for f in fr], dtype=torch.float64, device=device),
                    times=torch.tensor([f['t_center_s'] for f in fr], dtype=torch.float32, device=device))

    def geom_vector(self):
        """scene-level conditioning vector (FiLM input), from sar_meta only"""
        g = self.meta['geometry']
        f = self.meta['frames'][self.nf // 2]
        az = math.radians(g['scene_to_radar_azimuth_deg'])
        K = f['shift_en_m_per_mps_los']
        v = f['platform_velocity_enu_mps']
        return np.array([g['graze_deg'] / 45 - 1, math.sin(az), math.cos(az), g['squint_deg'] / 30, 1.0 if g['side'] == 'R' else -1.0,
                         g['slant_range_m'] / 1e6 - 0.8, v[0] / 7600, v[1] / 7600, v[2] / 7600, math.hypot(K[0], K[1]) / 100 - 1,
                         K[0] / 100, K[1] / 100, 1.0 if self.meta['radar']['pol'] == 'VV' else -1.0, 0.0, 0.0, 0.0], np.float32)


def box(x, k=BOX):
    """boxcar mean over k x k (real or complex), [T, H, W]"""
    if torch.is_complex(x):
        return torch.complex(box(x.real, k), box(x.imag, k))
    return F.avg_pool2d(x[:, None], k, 1, k // 2, count_include_pad=False)[:, 0]


def coherence(a, b, k=BOX):
    num = box(a * torch.conj(b), k)
    den = torch.sqrt(box(a.real ** 2 + a.imag ** 2, k) * box(b.real ** 2 + b.imag ** 2, k)) + 1e-20
    return num, (num.abs() / den).clamp(0, 1)


def sea_level_db(z1):
    """clip sea level from the image only: median of the channel-1 dB over a pixel subsample of the frames given"""
    p = (z1.real ** 2 + z1.imag ** 2)[:, ::8, ::8]
    return float(torch.median(10 * torch.log10(p.flatten() + 1e-12)))


def sublooks(z, geo, sign=None, r_off=0, c_off=0):
    """two azimuth sub-looks of complex frames z [T, H, W] (a full frame or a crop whose top-left pixel is (r_off, c_off)):
    remove the range carrier (geometry from sar_meta), split the 2-D spectrum by the sign of the frequency along iso-range"""
    T, H, W = z.shape
    dev = z.device
    sign = DEMOD_SIGN if sign is None else sign
    e = geo['x0'] + (c_off + torch.arange(W, device=dev, dtype=torch.float64)) * geo['pix']
    n = geo['y0'] - (r_off + torch.arange(H, device=dev, dtype=torch.float64)) * geo['pix']
    fx = torch.fft.fftfreq(W, d=geo['pix'], device=dev)                 # cycles per metre, east
    fy = -torch.fft.fftfreq(H, d=geo['pix'], device=dev)                # north (rows run south)
    looks = []
    for t in range(T):
        pc = geo['pc1'][t]
        R = torch.sqrt((e[None, :] - pc[0]) ** 2 + (n[:, None] - pc[1]) ** 2 + pc[2] ** 2)
        ph = (4 * math.pi / geo['wavelength']) * (R - R[H // 2, W // 2])
        ph = torch.remainder(ph, 2 * math.pi).float()
        zb = z[t] * torch.polar(torch.ones_like(ph), sign * ph)
        Z = torch.fft.fft2(zb)
        a = geo['iso'][t]
        fa = fx[None, :] * a[0] + fy[:, None] * a[1]
        looks.append((torch.fft.ifft2(Z * (fa > 0)), torch.fft.ifft2(Z * (fa <= 0)), Z))
    return looks


HALO = 48      # pixels of context kept around a crop for the local products (boxcars, CFAR window, sub-look FFT edges)


@torch.no_grad()
def classical_products(z1, z2, geo, sea_db=None, window=None, want_spectrum=False):
    """z1, z2: complex64 [T, H, W] FULL frames. window = (r0, r1, c0, c1): return the products for that crop only (the sea
    level, the ATI multilook and the relocation always use the full frames, so a crop gets the power relocated into it from
    anywhere in the scene; the local products are computed on the crop plus a HALO). Returns (x [T, C, h, w] float32, info)."""
    T, H, W = z1.shape
    dev = z1.device
    p1 = z1.real ** 2 + z1.imag ** 2
    if sea_db is None:
        sea_db = sea_level_db(z1)
    sea_lin = 10 ** (sea_db / 10)
    ci = {c: i for i, c in enumerate(CHANNELS)}
    # ---- full-frame part: ATI multilook, gate, relocation
    ifg, coh = coherence(z1, z2)
    phi = torch.angle(ifg)
    v = -phi / geo['rate']                                               # line-of-sight speed, + receding (m/s)
    Ke, Kn = geo['K'][:, 0][:, None, None], geo['K'][:, 1][:, None, None]
    gate = (p1 >= sea_lin * 10 ** (GATE_DB / 10)) & (coh >= GATE_COH)
    pooled = []                                            # [(window, v field, coherence, relocated power)] for the 'pooled' input set
    if INPUT_SET[0] == 'pooled':
        for wn in POOL_WINS:
            ifg_w, coh_w = coherence(z1, z2, wn)
            pooled.append([wn, -torch.angle(ifg_w) / geo['rate'], coh_w, torch.zeros((T, H * W), dtype=torch.float32, device=dev)])
            del ifg_w
    rel = torch.zeros((T, H * W), dtype=torch.float32, device=dev)
    for t in range(T):
        idx = torch.nonzero(gate[t].flatten(), as_tuple=False)[:, 0]
        if len(idx):
            rr0 = torch.div(idx, W, rounding_mode='floor').float()
            cc0 = (idx % W).float()
            for pw in pooled:                              # same gated pixels, relocated with the pooled speed field
                vt = pw[1][t].flatten()[idx]
                c = cc0 - Ke[t].flatten() * vt / geo['pix']
                r = rr0 + Kn[t].flatten() * vt / geo['pix']
                w = p1[t].flatten()[idx] / sea_lin
                cf, rf = torch.floor(c), torch.floor(r)
                for dc in (0, 1):
                    for dr in (0, 1):
                        cc, rr = cf + dc, rf + dr
                        ww = w * (1 - (c - cc).abs()) * (1 - (r - rr).abs())
                        ok = (cc >= 0) & (cc < W) & (rr >= 0) & (rr < H)
                        pw[3][t].index_add_(0, (rr[ok] * W + cc[ok]).long(), ww[ok])
            vt = v[t].flatten()[idx]
            c = cc0 - Ke[t].flatten() * vt / geo['pix']
            r = rr0 + Kn[t].flatten() * vt / geo['pix']
            w = p1[t].flatten()[idx] / sea_lin
            cf, rf = torch.floor(c), torch.floor(r)
            for dc in (0, 1):
                for dr in (0, 1):
                    cc, rr = cf + dc, rf + dr
                    ww = w * (1 - (c - cc).abs()) * (1 - (r - rr).abs())
                    ok = (cc >= 0) & (cc < W) & (rr >= 0) & (rr < H)
                    rel[t].index_add_(0, (rr[ok] * W + cc[ok]).long(), ww[ok])
    rel = rel.view(T, H, W)
    # ---- crop (+ halo) part
    if window is None:
        window = (0, H, 0, W)
    r0, r1, c0, c1 = window
    R0, R1, C0, C1 = max(r0 - HALO, 0), min(r1 + HALO, H), max(c0 - HALO, 0), min(c1 + HALO, W)
    sl = (slice(None), slice(R0, R1), slice(C0, C1))
    inner = (slice(None), slice(r0 - R0, r1 - R0), slice(c0 - C0, c1 - C0))
    z1c, z2c, p1c = z1[sl], z2[sl], p1[sl]
    h, w_ = R1 - R0, C1 - C0
    out = torch.empty((T, len(CHANNELS), r1 - r0, c1 - c0), dtype=torch.float32, device=dev)
    mag = (10 * torch.log10(p1c + 1e-12) - sea_db) / 10
    out[:, ci['mag_db']] = mag[inner]
    out[:, ci['ati_cos']] = torch.cos(phi[sl])[inner]
    out[:, ci['ati_sin']] = torch.sin(phi[sl])[inner]
    out[:, ci['ati_coh']] = coh[sl][inner]
    d = z1c - z2c
    out[:, ci['dpca_db']] = ((10 * torch.log10(d.real ** 2 + d.imag ** 2 + 1e-12) - sea_db) / 10).clamp(min=-6.0)[inner]
    out[:, ci['v_los']] = (v[sl] / 5)[inner]
    out[:, ci['shift_e']] = (Ke * v[sl] / 100)[inner]
    out[:, ci['shift_n']] = (Kn * v[sl] / 100)[inner]
    out[:, ci['reloc_pow']] = torch.log10(1 + rel[sl])[inner]
    # background = boxcar mean of the power clipped at 4 x the sea level, so bright targets do not raise their own background
    bg = F.avg_pool2d(p1c.clamp(max=4 * sea_lin)[:, None], CFAR_OUT, 1, CFAR_OUT // 2, count_include_pad=False)[:, 0]
    out[:, ci['cfar_db']] = ((10 * torch.log10((p1c + 1e-12) / (bg.clamp(min=1e-12)))) / 10)[inner]
    lk = sublooks(z1c, geo, r_off=R0, c_off=C0)
    for t in range(T):
        out[t, ci['sublook_coh']] = coherence(lk[t][0][None], lk[t][1][None])[1][0][inner[1:]]
    for lag, name in ((1, 'coh_lag1'), (2, 'coh_lag2')):
        for t in range(T):
            o = t + lag if t + lag < T else t - lag
            out[t, ci[name]] = coherence(z1c[t][None], z1c[o][None])[1][0][inner[1:]] if 0 <= o < T else 0.0
    out[:, ci['change_db']] = (mag - torch.median(mag, 0).values[None])[inner]
    for j, nm in enumerate(('look_e', 'look_n', 'look_u')):
        out[:, ci[nm]] = geo['look'][:, j][:, None, None]
    out[:, ci['k_e']] = Ke / 100
    out[:, ci['k_n']] = Kn / 100
    for wn, v_w, coh_w, rel_w in pooled:
        out[:, ci['v_los_w%d' % wn]] = (v_w[sl] / 5)[inner]
        out[:, ci['reloc_pow_w%d' % wn]] = torch.log10(1 + rel_w.view(T, H, W)[sl])[inner]
        out[:, ci['ati_coh_w%d' % wn]] = coh_w[sl][inner]
    info = dict(sea_db=sea_db, gated_pixels=int(gate.sum()))
    if want_spectrum:
        info['spectrum'] = lk[0][2]
    return out, info


def sublook_sign_test(clip_dir, device='cuda'):
    """which demodulation sign gives a compact azimuth spectrum (run once on a pilot clip; result fixed in DEMOD_SIGN)"""
    c = EasyClip(clip_dir)
    z1, _ = c.frames([9], device)
    geo = c.geometry([9], device)
    res = {}
    for s in (-1.0, 1.0):
        Z = sublooks(z1, geo, sign=s)[0][2]
        P = (Z.real ** 2 + Z.imag ** 2)
        fx = torch.fft.fftfreq(c.n, d=c.pix, device=device)
        fy = -torch.fft.fftfreq(c.n, d=c.pix, device=device)
        a = geo['iso'][0]
        fa = fx[None, :] * a[0] + fy[:, None] * a[1]
        res[s] = dict(frac_power_within_az_band=float(P[fa.abs() < 0.45].sum() / P.sum()), az_freq_rms=float(torch.sqrt((P * fa ** 2).sum() / P.sum())))
    return res
