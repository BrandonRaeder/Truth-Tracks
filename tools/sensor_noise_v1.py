"""MIT. Sensor noise v1: physically scaled photon-transfer noise for rendered RGB (the RGB only; labels are untouched).

    sensor_noise_v1.py <run_dir> [--model auto|<camera model>] [--out sensor] [--seed N]

The renderer writes tonemapped 8-bit sRGB (UE filmic). Each pixel is mapped back to scene-linear exposure x through the
fitted tone curve (tools/weather_exposure_v2.scene_from_display), turned into photo-electrons with the camera's actual
exposure, and re-rendered through the same curve:

  sensor exposure     H = (pi/4) T L t / N^2 with L = 1.2 x 2^EV100 (UE physical camera)  ->  H = 84.8 x / S  [lux s]
  signal              e_c = eta w_c p^2 H        eta = 2000 e-/(um^2 lux s) (green, BSI CMOS + IR cut, D65-like light),
                      w = (0.55, 1, 0.45) colour-filter responsivity (white-balance gains restore neutral -> R/B are noisier),
                      p = effective pixel pitch = camera sensor width / output width (rendering at lower resolution than
                      the native sensor bins: the photo-electrons of the native pixels add up; read noise adds in quadrature)
  saturation          ISO 12232 saturation: H_sat = 78 / S lux s (no clipping is imposed on the renderer's highlights)
  temporal noise      shot (Poisson), read sigma_r = sqrt(r_hi^2 + (r_lo 100 / S)^2) per native pixel (r_hi 1.6 e-,
                      r_lo 8 e-; downstream noise referred to the input falls with gain), dark current 2 e-/s/um^2,
                      row noise 0.1 sigma_r (shared across channels), 12-bit ADC quantisation over the ISO full-scale
  fixed pattern       PRNU 0.8 %, DSNU 0.4 e- per native pixel; seeded by the camera model, identical for all frames
  ISP                 chroma noise reduction (Gaussian sigma 1.2 px on colour differences, luma noise untouched), then
                      the output is clipped at black (black crush / lifted mean in the darks)
  auto exposure       (night runs) the camera's AE on top of the render's exposure prior: centre-weighted linear
                      average metering toward 0.18 * 2^bias (night bias -1 EV), smoothed over time, applied as sensor
                      gain within ISO 100 .. the class maximum and +-3 EV: more gain = fewer photo-electrons = more noise
No demosaicing, luma denoising, sharpening or compression. Noise is seeded per frame (deterministic for the same run inputs).
Writes <run>/<out>/rgb/<frame>.png and <run>/<out>/sensor_noise.json; with a sensor-effects set already present
(tools/sensor_effects_v1.py writes the same folder) that module calls noisy_display() itself.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = json.loads((ROOT / 'data/dataset/camera_models_v1.json').read_text(encoding='utf-8'))['models']
ETA = 2000.                       # e- per um^2 per lux s, green channel
RESP = np.array([.55, 1., .45])   # colour-filter responsivity relative to green
NATIVE_PITCH_UM = {'drone_4_3in': 3.3, 'drone_1in': 2.4, 'drone_tele_1_2in': 1.6, 'aerial_mapping_mf': 3.76, 'satellite_pushbroom_proxy': 4.,
                   'dashcam_1_2_8in': 2.9, 'automotive_8mp': 2.1, 'phone_main': 1.0, 'action_cam': 1.55, 'cctv_1_2_8in': 2.9, 'virtual_36mm': 6.}
R_HI, R_LO, DARK, PRNU, DSNU, ROW = 1.6, 8., 2., .008, .4, .1
CHROMA_NR_PX = 1.2               # ISP chroma noise reduction (Gaussian sigma on the colour-difference planes, pixels)


def _curve():
    from weather_exposure_v2 import display
    xs = np.exp(np.linspace(np.log(1e-7), np.log(80.), 8192)); return xs, display(xs)


_XS, _DS = _curve()


def to_linear(d):
    return np.exp(np.interp(d, _DS, np.log(_XS)))


def to_display(x, curve='ue'):
    """'ue': the renderer's filmic curve (identity round trip); 'video': a low-light video camera response: pure power
    1/2.2 from black (no linear toe; 0.18 -> 0.46 like the filmic curve, but darks lifted: 0.01 -> 31/255 instead of 12)
    with a soft highlight knee above 0.8 (sensor clip ~ x 1)."""
    x = np.maximum(x, 0.)
    if curve == 'video':
        v = x ** (1 / 2.2); k = v > .8
        v = np.where(k, .8 + .2 * (1 - np.exp(-(v - .8) / .2)), v)
        return np.clip(v, 0., 1.)
    from weather_exposure_v2 import display
    return display(x)


def model_params(model, width):
    if model == 'virtual_36mm':
        sw = 36.
    else:
        sw = float(CAMERAS[model]['sensor_width_mm'])
    native = NATIVE_PITCH_UM.get(model, 3.)
    p = max(sw * 1000. / width, native)          # effective (binned) pitch, never finer than the native pixel
    return dict(model=model, sensor_width_mm=sw, native_pitch_um=native, effective_pitch_um=round(p, 3), native_pixels_per_output=round((p / native) ** 2, 3))


def noisy_display(d, iso, exposure_s, prm, rng, fpn_rng=None, gain=1., pre=1., curve='ue'):
    """d: HxWx3 display-referred floats 0..1 -> noisy display floats. iso / exposure_s of the actual render; gain = camera AE
    gain applied as sensor gain (the effective ISO is iso * gain: more gain, fewer electrons per output value). pre: render
    headroom factor (night v1 renders darks 2 EV brighter than the camera exposure so the 8-bit PNG keeps shadow codes;
    x_camera = x_render * pre). curve: output response (see to_display)."""
    x = to_linear(np.clip(d, 0, 1)) * pre * gain
    S = max(float(iso) * gain, 1.); p = prm['effective_pitch_um']; n = prm['native_pixels_per_output']
    K = ETA * p * p * 84.8 / S                    # electrons per unit x (green)
    e = x * K * RESP                              # mean photo-electrons per channel
    fw = ETA * p * p * .78 * min(100. / S, 1.) * RESP.max()     # full scale at this ISO (green)
    H, W, _ = e.shape
    if fpn_rng is not None:
        prnu = 1 + PRNU * fpn_rng.standard_normal((H, W, 3)); dsnu = DSNU * math.sqrt(n) * fpn_rng.standard_normal((H, W, 3))
    else:
        prnu, dsnu = 1., 0.
    dark = DARK * p * p * exposure_s
    sig = rng.poisson(np.maximum(e * prnu + dark, 0.)).astype(np.float64) - dark
    sr = math.sqrt(R_HI ** 2 + (R_LO * 100. / S) ** 2) * math.sqrt(n)
    sig += sr * rng.standard_normal(sig.shape) + dsnu
    sig += (ROW * sr * rng.standard_normal((H, 1, 1)))
    step = fw / 4095.
    if step > 1.:
        sig = np.round(sig / step) * step
    xo = sig / (K * RESP)                         # white-balanced, black-subtracted (may be negative)
    if CHROMA_NR_PX > 0:                          # every camera ISP smooths chroma noise; luma noise is kept
        from scipy.ndimage import gaussian_filter
        dn = xo - x                               # filter the noise only, never the image's own colour edges / highlights
        Y = dn @ np.array([.2126, .7152, .0722]); C = dn - Y[..., None]
        C = np.stack([gaussian_filter(C[..., c], CHROMA_NR_PX) for c in range(3)], -1); xo = x + Y[..., None] + C
    xo = np.where(d >= 254.5 / 255., x, xo)       # saturated display pixels stay saturated
    xo = np.maximum(xo, 0.)                       # output black clip
    return to_display(xo, curve), dict(electrons_per_x_green=K, full_scale_e=fw, read_noise_e=sr, adc_step_e=step)


def frame_seed(run, frame):
    m = json.loads((Path(run) / 'manifest.json').read_text(encoding='utf-8-sig'))
    key = json.dumps([m.get('scene'), m.get('environment_utc'), m.get('preview_camera_position_enu_m'), m.get('preview_iso'), m.get('preview_exposure_s'), frame])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')


def meter(d):
    """Centre-weighted average metering of linear luminance (highlights capped at x = 4, as an averaging AE meter)."""
    Y = to_linear(d) @ np.array([.2126, .7152, .0722]); H, W = Y.shape
    v, u = np.mgrid[0:H, 0:W]; w = np.exp(-((u / W - .5) ** 2 + (v / H - .5) ** 2) / .18)
    return float((w * np.minimum(Y, 4.)).sum() / w.sum())


def apply(run, model='auto', out='sensor', log=print, seed=None, ae_bias_ev=None, iso_max=None, ae_tau_s=.7, headroom_ev=0., curve='ue'):
    """ae_bias_ev: camera auto-exposure on top of the render's exposure prior (night runs): per-frame metering toward
    0.18 * 2^bias, smoothed over time (tau ae_tau_s), applied as gain within ISO 100 .. iso_max and +-3 EV of the render."""
    from PIL import Image
    run = Path(run); m = json.loads((run / 'manifest.json').read_text(encoding='utf-8-sig'))
    iso = float(m.get('preview_iso') or 100) / 2 ** headroom_ev; pre = 2. ** -headroom_ev; t = float(m.get('preview_exposure_s') or .002); N = float(m.get('preview_f_number') or 8)
    frames = sorted((run / 'images/rgb').glob('*.png'))
    if not frames:
        return None
    W = Image.open(frames[0]).size[0]
    if model == 'auto':
        import night_v1
        cam = m.get('preview_camera_position_enu_m') or [0, 0, 2]
        model = night_v1.sensor_for(float(cam[2]), 'auto')   # ENU up above the scene origin ~ height above ground
    prm = model_params(model, W)
    fpn = np.random.default_rng(int.from_bytes(hashlib.sha256(model.encode()).digest()[:8], 'little'))
    dst = run / out / 'rgb'; dst.mkdir(parents=True, exist_ok=True)
    stats = []
    fpn_state = fpn.bit_generator.state
    fps = float((m.get('image_export') or {}).get('frame_rate_hz') or 30.); log_g = None
    for f in frames:
        i = int(f.stem); rng = np.random.default_rng(seed if seed is not None else frame_seed(run, i))
        fpn.bit_generator.state = fpn_state                    # same fixed pattern every frame
        d = np.asarray(Image.open(f).convert('RGB'), np.float64) / 255.
        gain = 1.
        if ae_bias_ev is not None:
            want = math.log2(.18 * 2 ** ae_bias_ev / max(meter(d) * pre, 1e-6))
            lo = max(math.log2(100. / iso), -3.); hi = min(math.log2((iso_max or iso) / iso), 3.)
            want = min(max(want, lo), hi)
            log_g = want if log_g is None else log_g + (want - log_g) * (1 - math.exp(-1. / (fps * ae_tau_s)))
            gain = 2 ** log_g
        o, info = noisy_display(d, iso, t, prm, rng, fpn, gain, pre, curve)
        Image.fromarray((np.clip(o, 0, 1) * 255 + .5).astype(np.uint8)).save(dst / f.name)
        g = to_linear(d[..., 1]) * pre * gain; med = float(np.median(g)); e_med = med * info['electrons_per_x_green']
        stats.append(dict(frame=i, ae_gain_ev=round(math.log2(gain), 3), effective_iso=round(iso * gain), median_x=round(med, 5), median_green_e=round(e_med, 2), median_snr=round(e_med / math.sqrt(e_med + info['read_noise_e'] ** 2) if e_med > 0 else 0., 3)))
    meta = dict(format='truthtracks_sensor_noise_v1', model=prm, iso=iso, auto_exposure=None if ae_bias_ev is None else dict(
                    bias_ev=ae_bias_ev, iso_max=iso_max, tau_s=ae_tau_s, metering='centre-weighted linear average, highlights capped at x=4',
                    target='0.18 * 2^bias', limits='ISO 100 .. iso_max, +-3 EV of the render exposure'), exposure_s=t, f_number=N, eta_e_per_um2_lux_s=ETA, colour_responsivity=RESP.tolist(),
                read_noise_e=dict(high_gain=R_HI, low_gain_at_iso100=R_LO), dark_e_per_um2_s=DARK, prnu=PRNU, dsnu_e=DSNU, row_noise_rel=ROW, chroma_nr_sigma_px=CHROMA_NR_PX, adc_bits=12,
                electrons_per_x_green=round(info['electrons_per_x_green'], 3), full_scale_e=round(info['full_scale_e'], 1), frames=stats,
                render_headroom_ev=headroom_ev, output_curve=curve,
                tone_curve='input: UE filmic matched by the ACES fit of tools/weather_exposure_v2 (inverted); output: ' + ('UE filmic' if curve == 'ue' else 'video power 1/2.2 + soft knee'),
                limitations=['no demosaic / luma denoise / sharpening / compression (chroma NR only)', 'inverse tone curve from 8-bit PNG (quantised shadows)',
                             'sensor class magnitudes, not a calibration of a specific camera', 'labels and depth are unchanged (RGB only)'])
    (run / out / 'sensor_noise.json').write_text(json.dumps(meta, indent=1) + '\n')
    log(f'  sensor noise: {model} pitch {prm["effective_pitch_um"]} um ISO {iso:g} -> {dst}')
    return meta


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(ROOT / 'tools'))
    ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--model', default='auto'); ap.add_argument('--out', default='sensor'); ap.add_argument('--seed', type=int)
    a = ap.parse_args(); r = apply(a.run, a.model, a.out, seed=a.seed); print(json.dumps({k: v for k, v in (r or {}).items() if k != 'frames'}, indent=1))
