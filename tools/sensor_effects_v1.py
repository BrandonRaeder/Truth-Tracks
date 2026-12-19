"""MIT. Sensor effects v1: offline lens distortion, vignetting, sensor noise and rolling shutter for dataset clips.

The renderer is an ideal pinhole with a global shutter (tools/run_dataset_export.py). For clips whose plan enables sensor
effects (tools/plan_dataset_v1.py), this writes a second, labelled image set beside the ideal one:

  <run>/sensor/rgb/<frame>.png        RGB through the camera model
  <run>/sensor/semantic|instance/     the label maps through the same geometric mapping (nearest sample)
  <run>/sensor/sensor.json            camera model, output intrinsics + distortion, readout, noise, what was applied

Geometry (applied identically to RGB and labels):
  distortion      Brown-Conrady radial, x_d = x_u (1 + k1 r^2 + k2 r^4) on normalised coordinates of the OUTPUT camera
                  (focal = the model's 36 mm-equivalent focal). The pinhole render uses a shorter focal (plan:
                  render_focal_mm_equiv_36) so the barrel-distorted corners stay inside the rendered frame.
  rolling shutter row v is read at t_mid + readout * (v / H - 1/2); the pixel is resampled from the global-shutter frame
                  displaced by the label pass's analytic optical flow (flow_px, pixels per frame interval) times that row
                  delay * fps. First-order approximation: flow is linearised over the readout, sky / NaN flow is taken
                  as zero, occlusion changes during the readout are not modelled.
Photometric (RGB only, on linearised sRGB):
  vignetting      gain 1 - v * (r / r_corner)^2
  noise           night v1: photon-transfer model of tools/sensor_noise_v1.py (inverse tone curve -> photo-electrons from the
                  clip's ISO / shutter and the model's sensor size at the output resolution -> shot, read, row, fixed
                  pattern, 12-bit ADC -> tone curve), seeded per frame; no denoising / sharpening / compression model.
                  (Before night v1: Poisson-Gaussian on linearised sRGB with g = min(ISO / 100, 64).)
The dense float layers (depth, normals, flow in labels/frames/*.npz) stay in the ideal pinhole frame; sensor.json gives
both intrinsics so they can be mapped.
"""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = json.loads((ROOT / 'data/dataset/camera_models_v1.json').read_text(encoding='utf-8'))['models']


def srgb_to_lin(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(a):
    a = np.clip(a, 0, 1); return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def undistort_lut(k1, k2, r_max, n=4096):
    """Radial map distorted -> undistorted normalised radius."""
    ru = np.linspace(0, r_max * 2.5, n * 4); rd = ru * (1 + k1 * ru ** 2 + k2 * ru ** 4)
    mono = np.concatenate([[True], np.diff(rd) > 0]); stop = np.argmin(mono) if not mono.all() else len(ru)
    return rd[:stop], ru[:stop]


def seed_fpn(model_name):
    import hashlib
    return int.from_bytes(hashlib.sha256(model_name.encode()).digest()[:8], 'little')


def apply(run, clip, out_name='sensor', log=print):
    run = Path(run); eff = clip.get('sensor_effects') or {}
    if not eff:
        return None
    cam = clip['camera']; model = CAMERAS[cam['model']]
    man = json.loads((run / 'manifest.json').read_text(encoding='utf-8-sig')); K = np.array(man['image_export']['camera']['intrinsics_row_major'], float).reshape(3, 3)
    W, H = clip['width'], clip['height']; fps = clip['fps']
    f_out = cam['focal_mm_equiv_36'] / 36. * W; f_r = K[0, 0]; cx, cy = K[0, 2], K[1, 2]
    k1, k2 = (model['distortion'].get('k1', 0.), model['distortion'].get('k2', 0.)) if eff.get('distortion') else (0., 0.)
    readout = model['rolling_shutter_readout_ms'] / 1000. if eff.get('rolling_shutter') else 0.
    vig = model['vignetting'] if eff.get('vignetting') else 0.
    expo = (clip.get('conditions') or {}).get('exposure', {}) or {}
    iso = float(expo.get('iso', man.get('preview_iso', 100))); g = min(iso / 100., 64.)
    exposure_s = float(expo.get('exposure_s', man.get('preview_exposure_s', .002)))
    noise = model['noise'] if eff.get('noise') else None
    if noise is not None:
        import sensor_noise_v1 as SN
        prm = SN.model_params(cam['model'], W)
        fpn = np.random.default_rng(int(seed_fpn(cam['model']))); fpn_state = fpn.bit_generator.state
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    xd, yd = (uu - cx) / f_out, (vv - cy) / f_out; rd = np.hypot(xd, yd)
    if k1 or k2:
        lut_d, lut_u = undistort_lut(k1, k2, float(rd.max()))
        ru = np.interp(rd, lut_d, lut_u); scale = np.where(rd > 1e-12, ru / np.maximum(rd, 1e-12), 1.)
    else:
        scale = np.ones_like(rd)
    us, vs = cx + xd * scale * f_r, cy + yd * scale * f_r     # source pixel in the pinhole render
    outside = float(((us < -.5) | (us > W - .5) | (vs < -.5) | (vs > H - .5)).mean())
    r_corner = math.hypot(W / 2, H / 2); gain = 1 - vig * (np.hypot(uu - cx, vv - cy) / r_corner) ** 2
    out = run / out_name
    for sub in ('rgb', 'semantic', 'instance'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    frames = sorted((run / 'images/rgb').glob('*.png')); labels = run / 'labels'
    flows = {}
    if readout:
        for f in sorted((labels / 'frames').glob('*.npz')):
            fl = np.load(f)['flow_px'].astype(np.float64); flows[int(f.stem)] = np.nan_to_num(fl, nan=0.)
    seed = int(clip['seed']) & 0x7fffffff
    for f in frames:
        i = int(f.stem); su, sv = us, vs
        if readout and flows:
            later = [k for k in flows if k > 0]   # frame 0 has no previous label frame: use the next frame's flow
            fl = flows[i] if i > 0 and i in flows else (flows[min(later)] if later else None)
            if fl is not None:
                tau = readout * (vs / H - .5) * fps
                fx = map_coordinates(fl[..., 0], [vs, us], order=1, mode='nearest'); fy = map_coordinates(fl[..., 1], [vs, us], order=1, mode='nearest')
                su, sv = us - fx * tau, vs - fy * tau
        rgb = np.asarray(Image.open(f).convert('RGB'), np.float64) / 255.
        lin = srgb_to_lin(rgb)
        res = np.stack([map_coordinates(lin[..., c], [sv, su], order=1, mode='nearest') for c in range(3)], -1)
        res *= gain[..., None]
        if noise:
            rng = np.random.default_rng([seed, i]); fpn.bit_generator.state = fpn_state
            disp, _ = SN.noisy_display(lin_to_srgb(res), iso, exposure_s, prm, rng, fpn)
        else:
            disp = lin_to_srgb(res)
        Image.fromarray((np.clip(disp, 0, 1) * 255 + .5).astype(np.uint8)).save(out / 'rgb' / f.name)
        ri, rj = np.clip(np.rint(sv), 0, H - 1).astype(int), np.clip(np.rint(su), 0, W - 1).astype(int)
        for sub in ('semantic', 'instance'):
            p = labels / sub / f.name
            if p.is_file():
                lab = np.array(Image.open(p)); Image.fromarray(lab[ri, rj]).save(out / sub / f.name)
    K_out = [f_out, 0, cx, 0, f_out, cy, 0, 0, 1]
    meta = dict(format='truthtracks_sensor_effects_v1', camera_model=cam['model'], model=model, applied=dict(eff), iso=iso, noise_gain=g, exposure_s=exposure_s,
                noise_model='photon_transfer (tools/sensor_noise_v1.py)' if noise else None, noise_pixel=prm if noise else None,
                output_intrinsics_row_major=K_out, render_intrinsics_row_major=K.ravel().tolist(), distortion=dict(model='brown_conrady_radial', k1=k1, k2=k2),
                rolling_shutter_readout_s=readout, row_time_convention='row v exposed at frame mid-exposure + readout * (v / H - 1/2)',
                vignetting=vig, outside_render_fraction=round(outside, 6), frames=len(frames),
                approximations=['rolling shutter from first-order analytic flow (zero on sky / NaN)', 'noise without ISP (no denoise / sharpening / compression)',
                                'labels resampled with nearest neighbour; dense npz layers remain in the render (pinhole) frame'])
    (out / 'sensor.json').write_text(json.dumps(meta, indent=1) + '\n')
    log(f'  sensor effects: {cam["model"]} {sorted(k for k, v in eff.items() if v)} outside={outside:.4f}')
    return meta
