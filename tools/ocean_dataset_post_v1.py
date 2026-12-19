"""MIT. Post stages of the ocean dataset v1 (tools/ocean_dataset_v1.py): optical sensor model, ship records from the
Unreal run, SAR stage call, labels, pruning and per-clip QA."""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import shutil
import struct
import subprocess
import threading
import time
import zlib
from pathlib import Path

import numpy as np

import ocean_dataset_v1 as O
from rfecho import cphd_io as cio

GRP = ('Ship_ChrisCraft1969', 'Ship_RowBoat', 'Ship_Yacht', 'Ship_Tartane', 'Ship_Motoryacht', 'Ship_NewPlayerBoat')
INDEX_LOCK = threading.Lock()
GPU_LOCK = threading.Lock()      # one SAR synthesis on the GPU at a time


def load_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def write_png16(path, a):
    """16-bit grey or RGB PNG (big-endian samples), zlib only."""
    a = np.ascontiguousarray(a.astype('>u2'))
    h, w = a.shape[:2]
    ct = 2 if a.ndim == 3 else 0
    rows = a.reshape(h, -1).view(np.uint8).reshape(h, -1)
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rows], 1).tobytes()

    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    with open(path, 'wb') as f:
        f.write(bytes([137, 80, 78, 71, 13, 10, 26, 10]) + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 16, ct, 0, 0, 0)) +
                chunk(b'IDAT', zlib.compress(raw, 3)) + chunk(b'IEND', b''))


# --------------------------------------------------------------------------------------------- optical sensor
def pan_weights(op):
    """Weights of the rendered linear B / G / R channels in the pan signal (NIR folded into red)."""
    w = {k: (b - a) * qe for k, (a, b, qe) in op['pan_weights'].items()}
    w['R'] += w.pop('NIR') * op['nir_over_red']
    t = sum(w.values())
    return np.array([w['R'], w['G'], w['B']]) / t


def optical_sensor(clip, sc):
    """Rendered RGB (proxy camera at detector sampling) -> panchromatic 1 m telescope frame camera:
    optical/raw/<frame>.png (16-bit grey PNG holding 12-bit DN), optical/display/<frame>.png (8-bit, clip-constant
    stretch), optical/optical.mp4, optical/optical_meta.json."""
    from PIL import Image
    from satellite_video_v1 import annular_mtf, srgb_to_linear
    op = sc['optical']
    files = sorted((clip.dir / 'ue_run/images/rgb').glob('*.png'))
    if not files:
        raise RuntimeError('no rendered RGB frames')
    frames = load_json(clip.dir / 'optical_frames.json')
    out_raw, out_disp = clip.dir / 'optical/raw', clip.dir / 'optical/display'
    for d in (out_raw, out_disp):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    rng = np.random.default_rng(sc['seed'] + 4242)
    ifov = op['ifov_rad']
    wts = pan_weights(op).astype(np.float32)
    h0, w0 = np.asarray(Image.open(files[0])).shape[:2]
    fy = np.fft.fftfreq(h0)[:, None]
    fx = np.fft.rfftfreq(w0)[None, :]
    rho = np.hypot(fx, fy)
    lam = op['effective_wavelength_um'] * 1e-6
    fcut = op['aperture_m'] * ifov / lam                              # diffraction cutoff, cycles / detector pixel
    m_diff = annular_mtf(rho / fcut, op['central_obscuration'])
    m_det = np.abs(np.sinc(fx) * np.sinc(fy))
    m_jit = np.exp(-2 * np.pi ** 2 * op['jitter_sigma_px'] ** 2 * rho ** 2)
    m_ab = np.exp(np.log(op['aberration_mtf_at_nyquist']) * (rho / .5) ** 2)
    mtf = (m_diff * m_det * m_jit * m_ab).astype(np.float32)
    nyq = lambda m: float(np.interp(0.5, fx[0], m[0]))
    mid_f = frames[len(frames) // 2]
    mtf_meta = dict(model='annular diffraction x square-pixel sinc x Gaussian jitter x aberration', effective_wavelength_um=lam * 1e6,
                    cutoff_cycles_per_px=fcut, q_lambda_f_over_p=1 / fcut, mtf_at_nyquist=nyq(mtf), diffraction_mtf_at_nyquist=nyq(m_diff),
                    detector_mtf_at_nyquist=nyq(m_det), jitter_sigma_px=op['jitter_sigma_px'],
                    aberration_mtf_at_nyquist=op['aberration_mtf_at_nyquist'],
                    airy_first_zero_px=1.22 * lam / op['aperture_m'] / ifov,
                    psf_fwhm_px_approx=1.03 * lam / op['aperture_m'] / ifov,
                    diffraction_limit_ground_m_mid=1.22 * lam / op['aperture_m'] * mid_f['slant_range_m'])
    sun = sc['geometry']['sun_elevation_deg']
    illum = math.sin(math.radians(sun)) if sun > 0 else 0.02 * math.exp(sun / 2.0) + 2e-5
    illum = max(illum, 2e-5)
    fw, rn, bits = op['full_well_e'], op['read_noise_e'], op['bit_depth']
    dark_dn = 64.0
    gain = fw / (2 ** bits - 1 - dark_dn)                             # e- per DN

    # flat field: remove the Unreal default post-process vignette (measured radial gain, data/dataset/ocean_optical_flatfield_v1.json)
    ffj = O.ROOT / 'data/dataset/ocean_optical_flatfield_v1.json'
    ff = None
    if ffj.is_file():
        fd = load_json(ffj)
        yy, xx = np.mgrid[:h0, :w0]
        rr = np.hypot((xx - (w0 - 1) / 2) / (w0 / 2), (yy - (h0 - 1) / 2) / (h0 / 2))
        ff = np.interp(rr, fd['r'], fd['gain']).astype(np.float32)

    def pan_of(f):
        lin = srgb_to_linear(np.asarray(Image.open(f).convert('RGB'), np.float32) / 255.0)
        p_ = lin @ wts
        return p_ / ff if ff is not None else p_
    mid = pan_of(files[len(files) // 2])
    ref = max(float(np.percentile(mid, 99.5)), 1e-3)
    # radiometry is relative: the render is exposure-normalised (weather exposure prior); the clip 99.5 percentile maps
    # to 70 % of full well in full sun, scaled by the solar illumination (twilight / night frames are photon starved)
    e_per_unit = 0.7 * fw * min(illum / 0.5, 1.6) / ref
    hp = float(np.median([f['proxy_height_m'] for f in frames]))
    el = float(np.median([f['sat_elevation_deg'] for f in frames]))
    am = 1.0 / max(math.sin(math.radians(el)), 0.15)
    haze = sc['weather'].get('aerosol_haze', True)
    tau_a = float(rng.uniform(0.05, 0.3)) * math.exp(-hp / 1500.0) if haze else 0.0
    tau = 0.0088 * op['effective_wavelength_um'] ** -4.05 * math.exp(-hp / 8000.0) + tau_a
    T = math.exp(-tau * am)
    path = (1 - T) * 0.25 * float(np.percentile(mid, 99))
    raws = []
    for k, f in enumerate(files):
        L = pan_of(f) * T + path
        L = np.fft.irfft2(np.fft.rfft2(L) * mtf, s=L.shape)
        e = np.clip(L, 0, None) * e_per_unit
        e = e + rng.standard_normal(e.shape, dtype=np.float32) * np.sqrt(e + rn ** 2)
        dn = np.clip(np.round(dark_dn + e / gain), 0, 2 ** bits - 1).astype(np.uint16)
        write_png16(out_raw / ('%06d.png' % k), dn)
        raws.append(dn)
    allv = np.stack(raws[::max(1, len(raws) // 8)]).astype(np.float32) - dark_dn
    lo, hi = float(np.percentile(allv, 1)), float(np.percentile(allv, 99.7))
    gam = 1 / 2.2
    disp = []
    for k, dn in enumerate(raws):
        x = np.clip((dn.astype(np.float32) - dark_dn - lo) / max(hi - lo, 1), 0, 1) ** gam
        u8 = (x * 255).astype(np.uint8)
        Image.fromarray(u8).save(out_disp / ('%06d.png' % k))
        disp.append(u8)
    try:
        from rfecho.videosar import write_mp4
        write_mp4(disp, str(clip.dir / 'optical/optical.mp4'), fps=op['fps'])
    except Exception as e:  # noqa: BLE001
        clip.log('mp4 failed: %s' % e)
    gsd = dict(cross_m=[float(min(f['gsd_cross_m'] for f in frames)), float(max(f['gsd_cross_m'] for f in frames))],
               along_look_m=[float(min(f['gsd_along_m'] for f in frames)), float(max(f['gsd_along_m'] for f in frames))],
               mid_cross_m=mid_f['gsd_cross_m'], mid_along_look_m=mid_f['gsd_along_m'], nadir_617km_m=ifov * 617e3,
               note='per frame in optical_frames.json: cross = IFOV x slant range, along-look = IFOV x slant range / '
                    'cos(local incidence) (true slant range and incidence on the curved Earth)')
    rec = dict(model='truthtracks_ocean_optical_pan_v1', band=op['band'], band_um=op['band_um'], frames=len(files),
               ifov_rad=ifov, aperture_m=op['aperture_m'], central_obscuration=op['central_obscuration'],
               pixel_pitch_um=op['pixel_pitch_um'], focal_length_m=op['pixel_pitch_um'] * 1e-6 / ifov,
               f_number=op['pixel_pitch_um'] * 1e-6 / ifov / op['aperture_m'], gsd=gsd, mtf=mtf_meta,
               pan_weights_rgb=dict(R=float(wts[0]), G=float(wts[1]), B=float(wts[2])), nir_over_red=op['nir_over_red'],
               illumination_factor=illum, sun_elevation_deg=sun, electrons_per_linear_unit=e_per_unit, gain_e_per_dn=gain,
               dark_dn=dark_dn, read_noise_e=rn, full_well_e=fw, bit_depth=bits,
               atmosphere=dict(proxy_height_m=hp, airmass=am, rayleigh_plus_aerosol_tau_above_proxy=tau, transmittance=T,
                               aerosol_tau_above_proxy=tau_a, path_radiance_linear=path, haze=bool(haze)),
               display=dict(lo_dn=lo, hi_dn=hi, gamma=gam),
               flat_field=dict(file='data/dataset/ocean_optical_flatfield_v1.json', applied=ff is not None,
                               note='Unreal default vignette removed with a median radial gain (approximate)'),
               limits='render at detector sampling (no sub-pixel aliasing); relative radiometry (Unreal weather exposure x '
                      'solar illumination); pan synthesised from rendered RGB with NIR approximated from red')
    (clip.dir / 'optical/optical_meta.json').write_text(json.dumps(rec, indent=1, default=float))
    return rec


# --------------------------------------------------------------------------------------------- ships / SAR / labels
def stage_ships(clip, sc):
    run = clip.dir / 'ue_run'
    man = load_json(run / 'manifest.json')
    vis = load_json(run / 'fleet_visuals.json')['models'] if (run / 'fleet_visuals.json').is_file() else {}
    cat = load_json(O.CATALOG)['models']
    by, vel = {}, {}
    for r in read_csv(run / 'fleet_poses.csv'):
        by.setdefault(r['target_id'], []).append(r)
    for r in read_csv(run / 'tracks.csv'):
        vel.setdefault(r['target_id'], []).append((float(r['velocity_east_mps']), float(r['velocity_north_mps'])))
    cmd_speed = {}
    fm = clip.dir / 'fleet/manifest.json'
    if fm.is_file():
        for act in load_json(fm).get('actors', []):
            v = act.get('speed_command_mps', (act.get('transit') or {}).get('speed_command_mps'))
            if act.get('id') and v is not None:
                cmd_speed[act['id']] = float(v)
    ships = []
    for a in man.get('fleet_visual_assignments', []):
        sid, m = a['id'], a['model_id']
        if sid not in by:
            continue
        rows = by[sid]
        bounds = None
        for part in (vis.get(m, {}).get('parts') or {}).values():
            b = np.asarray(part['bounds_m'], float) + np.asarray(part.get('position_flu_m', [0, 0, 0]), float)
            bounds = b if bounds is None else np.stack([np.minimum(bounds[0], b[0]), np.maximum(bounds[1], b[1])])
        c = cat.get(m, {})
        L = float(a.get('length_m') or c.get('length_m'))
        v = np.asarray(vel.get(sid) or [(0.0, 0.0)])
        sp = np.hypot(v[:, 0], v[:, 1])
        ships.append(dict(id=sid, model=m, display_name=c.get('display_name'), fleet_role=c.get('fleet_role'), class_name='ship',
                          length_m=L, beam_m=float(a.get('beam_m') or c.get('beam_m')), draft_m=float(c.get('draft_m') or 0.06 * L),
                          height_m=float(bounds[1][2]) if bounds is not None else 0.25 * L,
                          bounds_flu_m=bounds.tolist() if bounds is not None else None,
                          speed_mps=dict(mean=float(sp.mean()), min=float(sp.min()), max=float(sp.max())),
                          froude_number_mean=float(sp.mean() / math.sqrt(9.80665 * L)),
                          speed_command_mps=cmd_speed.get(sid),
                          motion_model='spectral_pressure_displacement',
                          course_deg_mean=float(math.degrees(math.atan2(v[:, 0].mean(), v[:, 1].mean())) % 360),
                          wake=bool(sc['ships']['wakes']), paint=a.get('paint_selected'),
                          hull_material='grp_wood' if m in GRP else 'steel', rights=c.get('rights'),
                          pose_t=[float(r['time_s']) for r in rows],
                          pose_pos=[[float(r['east_m']), float(r['north_m']), float(r['up_m'])] for r in rows],
                          pose_quat=[[float(r['qx']), float(r['qy']), float(r['qz']), float(r['qw'])] for r in rows]))
    (clip.dir / 'ships.json').write_text(json.dumps(dict(
        schema='truthtracks_ocean_ships_v1', frame='scene ENU (m); body FLU (+X fwd, +Y port, +Z up, z=0 still water); '
        'quaternion xyzw body->ENU; poses at 30 Hz on the simulation clock (t=0 clip start, COA at 5 s)', ships=ships)))
    return ships


def keep_raw_for(cid, args):
    """Raw phase history kept for --keep-raw, or for a deterministic --keep-raw-fraction subset of clips."""
    if getattr(args, 'keep_raw', False):
        return True
    import hashlib
    f = float(getattr(args, 'keep_raw_fraction', 0.0) or 0.0)
    return int(hashlib.sha256(cid.encode()).hexdigest()[:8], 16) / 0xffffffff < f


def stage_sar(clip, sc, args):
    if clip.state().get('sar') == 'done' and (clip.dir / 'sar/sar_meta.json').is_file():
        return load_json(clip.dir / 'sar/sar_meta.json')
    t0 = time.perf_counter()
    cmd = [str(O.RADAR_PY), str(O.ROOT / 'tools/ocean_sar_v1.py'), '--clip', str(clip.dir)]
    if getattr(args, 'far_clutter', False):
        cmd.append('--far-clutter')
    if keep_raw_for(clip.id, args):
        cmd.append('--keep-raw')
    cmd += ['--mbp-speeds', getattr(args, 'mbp_speeds', '5,8,12.5,20'),
            '--mbp-heading-offsets', getattr(args, 'mbp_heading_offsets', '0,22.5,45,67.5')]
    O.wait_gpu_pause(clip.dir.parents[1])
    with GPU_LOCK, open(clip.dir / 'sar.log', 'w') as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=O.ROOT)
    clip.log('sar exit %d in %.0f s' % (r.returncode, time.perf_counter() - t0))
    if r.returncode:
        raise RuntimeError('SAR synthesis failed (sar.log)')
    clip.mark(sar='done')
    return load_json(clip.dir / 'sar/sar_meta.json')


def _box_track(it):
    for k in ('track_id', 'track', 'group', 'key', 'id'):
        if it.get(k) is not None:
            return str(it[k])
    return ''


def stage_labels(clip, sc, ships):
    """labels/labels.json: ship details + per optical frame pose, velocity, 2D/3D boxes and visibility flags."""
    run = clip.dir / 'ue_run'
    frames = load_json(clip.dir / 'optical_frames.json')
    tr = {}
    for r in read_csv(run / 'tracks.csv'):
        tr.setdefault(r['target_id'], {})[int(round(float(r['time_s']) * 30))] = r
    boxes = {}
    for f in frames:
        p = run / 'labels/boxes' / ('%06d.json' % f['frame'])
        j = load_json(p) if p.is_file() else []
        boxes[f['frame']] = j.get('instances', j.get('boxes', [])) if isinstance(j, dict) else j
    sar_l = load_json(clip.dir / 'sar/sar_labels.json') if (clip.dir / 'sar/sar_labels.json').is_file() else {'ships': []}
    sar_by = {x['id']: x for x in sar_l['ships']}
    out = []
    vis = {}
    vcsv = run / 'labels/shapes/visibility.csv'
    if vcsv.is_file():
        for r_ in read_csv(vcsv):
            def num(x):
                try:
                    return float(x)
                except (TypeError, ValueError):
                    return None
            vis[(int(r_['frame']), r_['target_id'])] = dict(
                in_frame_fraction=num(r_['in_frame_fraction']), camera_visible_fraction=num(r_['camera_visible_fraction']),
                radar_visible_fraction=num(r_['radar_visible_fraction']), camera_los=r_['camera_los'] == '1',
                radar_los=r_['radar_los'] == '1', camera_px=num(r_['camera_px']), radar_px=num(r_['radar_px']))
    for s in ships:
        fr = []
        for f in frames:
            r = tr.get(s['id'], {}).get(int(round(f['t_s'] * 30)))
            box = next((it for it in boxes.get(f['frame']) or [] if _box_track(it) == s['id'] or _box_track(it).endswith(s['id'])), None)
            rec = dict(frame=f['frame'], t_s=f['t_s'])
            if r:
                rec.update(position_enu_m=[float(r['east_m']), float(r['north_m']), float(r['up_m'])],
                           velocity_enu_mps=[float(r['velocity_east_mps']), float(r['velocity_north_mps']), float(r['velocity_up_mps'])])
            if box:
                rec.update({k: box.get(k) for k in ('modal_box', 'amodal_box', 'pixels', 'truncation', 'box3d_enu', 'box_3d', 'box3d') if k in box})
            rec['in_frame'] = bool(box)
            rec['visible_line_of_sight'] = bool(box) and (box.get('pixels') or 0) > 0
            rec['cloud_occlusion'] = None
            v = vis.get((f['frame'], s['id']))
            if v:
                rec['shape_visibility'] = v
            fr.append(rec)
        d = {k: v for k, v in s.items() if not k.startswith('pose_')}
        d['sar'] = sar_by.get(s['id'])
        d['optical'] = dict(frames=fr)
        d['optical_visible_frames'] = int(sum(x['visible_line_of_sight'] for x in fr))
        out.append(d)
    doc = dict(schema='truthtracks_ocean_labels_v1', clip=clip.id,
               visibility_mode='always: every ship in every frame, with per-frame flags in_frame / visible_line_of_sight '
                               '+ shape_visibility (tools/shape_labels_v1.py: camera / radar visible fractions and LOS; '
                               'polygons, RLE masks, hull, footprint, SAR layover / shadow in ue_run/labels/shapes/<frame>.json) '
                               '(Unreal label pass: hull pixels not hidden by waves / other ships); cloud_occlusion not '
                               'evaluated in v1 (labels see through clouds)',
               ships=out, optical_frame_px=sc['optical']['frame_px'], optical_fps=sc['optical']['fps'])
    (clip.dir / 'labels').mkdir(exist_ok=True)
    (clip.dir / 'labels/labels.json').write_text(json.dumps(doc, indent=1, default=float))
    shutil.copy(run / 'tracks.csv', clip.dir / 'labels/tracks.csv')
    return doc


def stage_label_post(clip, sc):
    """tools/labels_v1.py (boxes, instance / semantic maps, float layers) then tools/shape_labels_v1.py (polygons, RLE
    masks, hull / footprint, visibility fractions; not gating) on the Unreal run."""
    run = clip.dir / 'ue_run'
    if clip.state().get('labels_v1') != 'done':
        t0 = time.perf_counter()
        with open(clip.dir / 'labels_v1.log', 'w') as lf:
            r = subprocess.run([str(O.PY), str(O.ROOT / 'tools/labels_v1.py'), str(run)], stdout=lf, stderr=subprocess.STDOUT, cwd=O.ROOT)
        clip.log('labels_v1 exit %d in %.0f s' % (r.returncode, time.perf_counter() - t0))
        if r.returncode:
            raise RuntimeError('labels_v1 failed (labels_v1.log)')
        sc['timing'] = dict(sc.get('timing', {}), labels_v1_s=time.perf_counter() - t0)
        clip.mark(labels_v1='done')
    if clip.state().get('shape_labels') is None and (O.ROOT / 'tools/shape_labels_v1.py').is_file():
        t0 = time.perf_counter()
        with open(clip.dir / 'shape_labels.log', 'w') as lf:
            r = subprocess.run([str(O.PY), str(O.ROOT / 'tools/shape_labels_v1.py'), str(run), '--visibility', 'always'],
                               stdout=lf, stderr=subprocess.STDOUT, cwd=O.ROOT, timeout=3600)
        clip.log('shape_labels exit %d in %.0f s' % (r.returncode, time.perf_counter() - t0))
        sc['timing'] = dict(sc.get('timing', {}), shape_labels_s=time.perf_counter() - t0)
        clip.mark(shape_labels='done' if r.returncode == 0 else 'failed')
    if clip.state().get('tracks') is None:
        t0 = time.perf_counter()
        scope = ['--gt-scope', 'all'] + (['--box-scope', 'always'] if clip.state().get('shape_labels') == 'done' else [])
        with open(clip.dir / 'track_export.log', 'w') as lf:
            r = subprocess.run([str(O.PY), str(O.ROOT / 'tools/track_export_v1.py'), str(run), '--pov', 'satellite', '--no-ts'] + scope,
                               stdout=lf, stderr=subprocess.STDOUT, cwd=O.ROOT, timeout=3600)
        clip.log('track_export exit %d in %.0f s' % (r.returncode, time.perf_counter() - t0))
        sc['timing'] = dict(sc.get('timing', {}), track_export_s=time.perf_counter() - t0)
        clip.mark(tracks='done' if r.returncode == 0 else 'failed')


def prune_run(clip, keep_every=20):
    """Drop the raw label EXRs and the float label layers (labels/frames/*.npz) except every keep_every-th frame."""
    fd = clip.dir / 'ue_run/labels/frames'
    raw = clip.dir / 'ue_run/labels/raw'
    n = 0
    if raw.is_dir() and clip.state().get('labels_v1') == 'done':
        n += sum(f.stat().st_size for f in raw.rglob('*') if f.is_file())
        shutil.rmtree(raw)
    for f in sorted(fd.glob('*.npz')) if fd.is_dir() else []:
        try:
            k = int(f.stem)
        except ValueError:
            continue
        if k % keep_every:
            n += f.stat().st_size
            f.unlink()
    return n


def stage_qa(clip, sc, labels):
    q = dict(checks={}, passed=True)

    def chk(name, ok, **kw):
        q['checks'][name] = dict(ok=bool(ok), **kw)
        q['passed'] &= bool(ok)
    nf = len(list((clip.dir / 'optical/raw').glob('*.png')))
    chk('optical_frames', nf >= int(O.DURATION * sc['optical']['fps']), frames=nf)
    raw = clip.dir / 'sar/collect.cphd'
    try:
        col = cio.load_collect(raw if raw.is_file() else clip.dir / 'sar/collect_header.cphd')
        chk('cphd_readable', col.num_vectors > 100 and col.num_samples > 100, pulses=col.num_vectors, samples=col.num_samples,
            raw_kept=raw.is_file())
    except Exception as e:  # noqa: BLE001
        chk('cphd_readable', False, error=str(e))
    fj = clip.dir / 'sar/frames/frames.json'
    if fj.is_file():
        fm = load_json(fj)
        miss = [f for f in fm['files'].values() if not (clip.dir / 'sar/frames' / f).is_file()]
        chk('sar_frame_products', not miss and fm['n_frames'] > 5, frames=fm['n_frames'], hypotheses=len(fm['hypotheses']), missing=miss)
    else:
        chk('sar_frame_products', False, error='frames.json missing')
    try:
        if not raw.is_file():
            raise FileNotFoundError('raw CPHD not kept for this clip (cphdcheck runs on kept-raw clips)')
        r = subprocess.run([str(O.RADAR_PY.parent / 'cphdcheck.exe'), str(raw)],
                           capture_output=True, text=True, timeout=900)
        txt = r.stdout + r.stderr
        errs = [ln.strip() for ln in txt.splitlines() if '[Error]' in ln]
        (clip.dir / 'sar/cphdcheck.txt').write_text(txt)
        # recorded, not gating: the remaining errors come from the rfecho.orbit template (being fixed upstream)
        q['checks']['cphdcheck'] = dict(ok=not errs, gating=False, errors=errs[:20],
                                        warnings=sum('[Warning]' in ln for ln in txt.splitlines()))
    except Exception as e:  # noqa: BLE001
        q['checks']['cphdcheck'] = dict(ok=False, gating=False, error=str(e))
    ships = labels['ships']
    chk('ships_present', len(ships) >= 1, ships=len(ships))
    vis = sum(1 for s in ships if s['optical_visible_frames'] > 0)
    chk('optical_ship_in_label_pass', vis >= 1, visible_ships=vis)
    img = np.load(clip.dir / 'sar/image.npy')
    p = np.abs(img) ** 2
    bg = float(np.median(p))
    rows, big = [], []
    for s in ships:
        sl = s.get('sar')
        if not sl:
            continue
        # search the union of the true footprint box and the Doppler-displaced apparent box (the apparent one can
        # leave the image for fast radial movers)
        bt, ba = sl['box_px'], sl['apparent_box_px']
        x0, y0, x1, y1 = [int(round(v)) for v in (min(bt[0], ba[0]), min(bt[1], ba[1]), max(bt[2], ba[2]), max(bt[3], ba[3]))]
        x0, y0, x1, y1 = max(x0 - 4, 0), max(y0 - 4, 0), min(x1 + 4, p.shape[1]), min(y1 + 4, p.shape[0])
        pk = float(p[y0:y1, x0:x1].max()) if x1 > x0 and y1 > y0 else 0.0
        fr = [f for f in s['optical']['frames'] if 'position_enu_m' in f]
        mid = min(fr, key=lambda f: abs(f['t_s'] - sl['t_coa_s'])) if fr else None
        dpos = float(np.hypot(*(np.asarray(mid['position_enu_m'][:2]) - np.asarray(sl['position_enu_m'][:2])))) if mid else None
        row = dict(id=s['id'], model=s['model'], length_m=s['length_m'], peak_over_median_db=10 * math.log10(pk / bg + 1e-30),
                   in_image=sl['in_image'], optical_sar_position_diff_m=dpos)
        rows.append(row)
        if sl['in_image'] and s['length_m'] >= 30:
            big.append(row)
    chk('sar_ship_contrast', all(r['peak_over_median_db'] > 6 for r in big), ships=rows,
        rule='ships >= 30 m inside the image peak > 6 dB over the clutter median (small GRP boats may sit below clutter)')
    # at least 2 ships inside both the optical frame and the SAR image at the mid frame
    W, H = sc['optical']['frame_px']
    def opt_in(sh):
        fr = sh['optical']['frames']
        f = fr[len(fr) // 2] if fr else {}
        b = f.get('amodal_box') or f.get('modal_box')
        return bool(b) and b[0] < W and b[2] > 0 and b[1] < H and b[3] > 0
    n_opt = sum(opt_in(sh) for sh in ships)
    n_sar = sum(bool((sh.get('sar') or {}).get('in_image')) for sh in ships)
    n_both = sum(opt_in(sh) and bool((sh.get('sar') or {}).get('in_image')) for sh in ships)
    chk('ships_in_both_frames', n_both >= 2, optical_mid=n_opt, sar=n_sar, both=n_both, ships=len(ships))
    q['ship_counts'] = dict(total=len(ships), optical_mid=n_opt, sar=n_sar, both=n_both)
    chk('optical_sar_same_track', all(r['optical_sar_position_diff_m'] is not None and r['optical_sar_position_diff_m'] < 2.0
                                       for r in rows), note='SAR label pose at COA vs optical label track at the nearest frame')
    (clip.dir / 'qa.json').write_text(json.dumps(q, indent=1, default=float))
    return q


def clip_bytes(d):
    return sum(f.stat().st_size for f in Path(d).rglob('*') if f.is_file())


def finish_clip(root, clip, sc, args):
    t0 = time.perf_counter()
    ships = stage_ships(clip, sc)
    stage_label_post(clip, sc)
    if 'optical' in args.modes:
        optical_sensor(clip, sc)
    t_opt = time.perf_counter() - t0
    t1 = time.perf_counter()
    if 'sar' in args.modes:
        stage_sar(clip, sc, args)
    t_sar = time.perf_counter() - t1
    labels = stage_labels(clip, sc, ships)
    freed = prune_run(clip)
    q = stage_qa(clip, sc, labels)
    nbytes = clip_bytes(clip.dir)
    sc['timing'] = dict(sc.get('timing', {}), optical_post_s=t_opt, sar_s=t_sar, finish_s=time.perf_counter() - t0)
    (clip.dir / 'scenario.json').write_text(json.dumps(sc, indent=1))
    g = sc['geometry']
    rec = dict(clip=clip.id, dir=str(clip.dir.relative_to(root)), qa_passed=q['passed'], bytes=nbytes,
               ship_counts=q.get('ship_counts'), ship_model_pool_size=sc['ships'].get('model_pool_size'),
               subset=sc.get('subset'), route_model=sc['ships'].get('route_model', 'full_route_in_circle_v1'), ship_speeds_mps=[round(sh['speed_mps']['mean'], 2) for sh in ships],
               sea_state=sc['sea']['sea_state_class'], wind_u10_mps=sc['sea']['wind_u10_mps'], light=sc['lighting']['light_class'],
               sun_elevation_deg=g['sun_elevation_deg'], cloud=sc['weather']['cloud_preset'], fog=bool(sc['weather']['fog']),
               ships=[s['model'] for s in ships], graze_deg=g['graze_deg'], squint_deg=g['squint_deg'], side=g['side'],
               node=g['node'], alt_km=g['alt_km'], bandwidth_mhz=sc['sar']['bandwidth_hz'] / 1e6, pol=sc['sar']['pol'],
               timing=sc['timing'], freed_label_bytes=freed,
               finished_utc=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
    with INDEX_LOCK:
        with open(Path(root) / 'index.jsonl', 'a') as f:
            f.write(json.dumps(rec, default=float) + '\n')
    clip.mark(done=True, qa_passed=q['passed'], bytes=nbytes)
    return rec
