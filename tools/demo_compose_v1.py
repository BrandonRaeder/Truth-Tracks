"""MIT. Demo composer v1: one recorded run directory -> demo videos (4-panel grid + single-panel variants) as H.264 MP4.

    .venv/Scripts/python.exe tools/demo_compose_v1.py <run_dir> --out reports/screenshots/progress/demo.mp4
        [--title "..."] [--footer "..."] [--pov auto|ground|drone|aerial|satellite] [--size WxH] [--layout auto|grid|row|stack]
        [--end-card 4]
        [--single raw,tracks,depth,boxes | --all-variants] [--no-grid] [--trail-s 3] [--boxes3d] [--classes a,b,...]
        [--min-box-px 4] [--sensor auto|on|off] [--rgb-dir DIR] [--tracks-dir DIR] [--track-product gt|sensor]
        [--fps F] [--hold N] [--still FRAME] [--start F] [--end F] [--workers N]

Panels (grid order):
  1 Raw sensor video  RGB frames without labels: run/sensor/rgb (sensor-effects variant: lens distortion, vignetting,
                      noise) when --sensor auto/on and it exists, else run/images/rgb; --rgb-dir replaces it (e.g. a
                      grayscale satellite pan stack: matched by file stem, else by order; scaled when its resolution
                      differs from the render).
  2 Tracks            per-track trails (last --trail-s seconds of track positions, fading), the current track position,
                      a velocity arrow (direction = track velocity, length = --arrow-s seconds of travel, clamped for
                      legibility), ID / class / speed (km/h) tag, colour = hash(track key) (stable over the clip and
                      shared with the detection tags of the same track), track count readout.
                      Track source, first available:
                        a) track products of tools/track_export_v1.py (<run>/tracks_v1 or --tracks-dir): state from
                           tracks_gt_wgs84.csv (ENU, speed_mps, course, track_number = displayed ID), image association
                           from coco_video.json (target_id + amodal bbox) or mot/gt/gt.txt; --track-product sensor uses
                           the SIMULATED tracker products (sensor/tracks_sensor_wgs84.csv + sensor/mot_sensor.txt);
                        b) run/tracks.csv (lane / fleet targets) + run/crowd_tracks.csv (crowd agents) for state and
                           labels/boxes track_id for the association; IDs = 1 + rank of the sorted target id (the same
                           numbering the exporter uses);
                        c) labels/boxes only: bottom centre of box3d_enu per label frame, velocity by finite differences.
                      Track positions are the target reference point at ground level (tracks.csv / crowd_tracks.csv and
                      the exporter: bottom centre of the 3D box, verified to < 0.1 m against box3d_enu) and are projected
                      with the per-frame label camera of labels/frames.json (world_to_camera = ENU -> right/down/forward,
                      pinhole intrinsics), so trails stay attached to the ground under each object for moving cameras.
  3 Depth             labels/frames/<frame>.npz depth_m (view z), log-scaled turbo colour map with a clip-constant range
                      (robust percentiles of sampled frames), sky (inf) dark, labelled scale bar in metres.
  4 Ground-truth boxes labels/boxes modal boxes (visible extent) with class tags, class colours from a fixed high-contrast
                      demo palette (labels_v1 colours for classes outside it); --boxes3d adds projected box3d_enu
                      wireframes. Classes: --classes (default dynamic objects: person, rider, cyclist, car, van, truck,
                      bus, motorcycle, bicycle (only when it carries a track id / parent), other_vehicle, boat, aircraft
                      + every animal / wildlife class found in data/labels/labels_v1.json); --pov satellite restricts to
                      ground vehicles + aircraft. Static "pieces" classes never get boxes. The dashcam ego vehicle
                      (meta.json rig_params.vehicle) is excluded everywhere.

Sensor variant: overlays are mapped through the run's sensor.json camera (render pinhole -> Brown-Conrady radial distortion
with the output focal) and the depth map is resampled with the same mapping, so every panel stays registered with the
sensor RGB (rolling shutter is not modelled in the overlay mapping).

Layouts (--layout auto): 4 panels -> 2x2 grid + sidebar on 1920x1080 (eye level). 2 panels (drone / satellite: raw +
tracks) fill the frame: sources at least 2:1 wide (SkySat 2560x1080) stack vertically with a compact sidebar, others sit
side by side with an info strip below; without --size the canvas is 2560 px wide and as tall as the content (no empty
bands). Single-panel variants keep the source resolution. Sidebar / strip: classes, tracks, TRACK PRODUCTS (the
tools/track_export_v1.py products of the clip with counts: STANAG 4676, STANAG 4609 MPEG-TS, MISB ST 0601/0903 KLV, CoT,
GeoJSON/CSV, MOT/KITTI/COCO), ground-truth layers. The main video ends with a --end-card seconds card listing the track
products (format, content counts, files, size), also saved as <out>_products.png.
Tracks panel declutter: aircraft / vessels are always tagged; then moving tracks, fastest first; small stationary
targets (parking rows) get one tag per neighbourhood; displaced tags get a leader line; trails of small targets are thin.

Outputs: <out>.mp4 (grid), <out>_<variant>.mp4 per single-panel variant, <out>.json sidecar (inputs, track source,
counts per class, frames, layout, end card, ffmpeg arguments), and with --still the PNG still of that frame next to each MP4.
Encoding: raw RGB frames piped to ffmpeg (imageio_ffmpeg if installed, else ffmpeg on PATH), libx264 -preset slow
-crf 16 -pix_fmt yuv420p -movflags +faststart; fps = run fps (image_frames.csv spacing) unless --fps; --hold N repeats
every frame N times (slow motion for short test clips). Frames are rendered in a process pool.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
LABELS_JSON = ROOT / 'data/labels/labels_v1.json'
FORMAT = 'truthtracks_demo_compose_v1'
VARIANTS = ['raw', 'tracks', 'depth', 'boxes']
CAPTIONS = {'raw': 'Raw sensor video', 'tracks': 'Tracks', 'depth': 'Depth', 'boxes': 'Ground-truth boxes'}

DYNAMIC_DEFAULT = ['person', 'rider', 'cyclist', 'car', 'van', 'truck', 'bus', 'motorcycle', 'bicycle', 'other_vehicle',
                   'boat', 'ship', 'aircraft', 'helicopter', 'uav', 'animal']
SATELLITE_CLASSES = ['car', 'van', 'truck', 'bus', 'motorcycle', 'other_vehicle', 'aircraft', 'helicopter']
PRIORITY_TAG_CLASSES = {'aircraft', 'helicopter', 'uav', 'boat', 'ship'}   # always tagged on the tracks panel
RAW_DIR_NOTES = {'pan': 'PAN 450–900 nm · 11-bit DN, display stretch'}
ANIMAL_RE = re.compile(r'(^|_)(animal|animals|wildlife|fauna|livestock|poultry|mammal|ungulate|dog|cat|bird|birds|cattle|cow|'
                       r'horse|sheep|goat|deer|elk|moose|elephant|giraffe|zebra|antelope|gazelle|impala|wildebeest|buffalo|'
                       r'bison|camel|pig|boar|bear|wolf|fox|kangaroo|reindeer|caribou|monkey|baboon|lion|leopard|cheetah|'
                       r'rhino|hippo|ostrich|penguin|seal|walrus|gull|duck|goose|chicken|llama|alpaca|yak|donkey|mule)($|_)', re.I)
ANIMAL_FIELDS = ('category', 'group', 'family', 'supercategory', 'kind')
# fixed high-contrast demo palette: labels_v1 vehicle colours are near-identical dark blues (Cityscapes convention)
CLASS_COLOURS = {
    'person': (255, 77, 109), 'rider': (255, 146, 43), 'cyclist': (255, 146, 43), 'bicycle': (255, 212, 59),
    'car': (77, 171, 247), 'van': (32, 201, 151), 'truck': (177, 151, 252), 'bus': (229, 153, 247),
    'motorcycle': (148, 216, 45), 'other_vehicle': (165, 216, 255), 'boat': (21, 170, 191), 'ship': (21, 170, 191),
    'aircraft': (248, 249, 250), 'helicopter': (233, 236, 239), 'uav': (206, 212, 218), 'animal': (255, 168, 120)}
TRACK_PALETTE = [(255, 107, 107), (255, 169, 77), (255, 212, 59), (169, 227, 75), (105, 219, 124), (56, 217, 169),
                 (59, 201, 219), (77, 171, 247), (116, 143, 252), (151, 117, 250), (218, 119, 242), (247, 131, 172),
                 (255, 135, 135), (255, 192, 120), (255, 224, 102), (192, 235, 117), (140, 233, 154), (99, 230, 190),
                 (102, 217, 232), (116, 192, 252), (145, 167, 255), (177, 151, 252), (229, 153, 247), (250, 162, 193)]
BG = (14, 16, 20)
PANEL_BG = (22, 25, 31)
TEXT = (236, 239, 244)
TEXT_DIM = (150, 158, 172)
ACCENT = (77, 171, 247)
SKY_DEPTH = (10, 12, 18)
FONT_FILES = {'regular': ['C:/Windows/Fonts/segoeui.ttf', 'C:/Windows/Fonts/arial.ttf', 'DejaVuSans.ttf'],
              'semibold': ['C:/Windows/Fonts/seguisb.ttf', 'C:/Windows/Fonts/segoeuib.ttf', 'C:/Windows/Fonts/arialbd.ttf',
                           'DejaVuSans-Bold.ttf'],
              'bold': ['C:/Windows/Fonts/segoeuib.ttf', 'C:/Windows/Fonts/arialbd.ttf', 'DejaVuSans-Bold.ttf'],
              'mono': ['C:/Windows/Fonts/consola.ttf', 'C:/Windows/Fonts/cour.ttf', 'DejaVuSansMono.ttf']}
SS = 2  # overlay supersampling (anti-aliased lines)


# ------------------------------------------------------------------------------------------------ small helpers
def load_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return default


_FONTS = {}


def font(kind, size):
    key = (kind, int(size))
    if key not in _FONTS:
        f = None
        for path in FONT_FILES[kind]:
            try:
                f = ImageFont.truetype(path, int(size))
                break
            except OSError:
                continue
        _FONTS[key] = f or ImageFont.load_default()
    return _FONTS[key]


def text_size(draw, s, f):
    b = draw.textbbox((0, 0), s, font=f)
    return b[2] - b[0], b[3] - b[1], b[1]


def track_colour(key):
    h = int(hashlib.md5(str(key).encode()).hexdigest()[:8], 16)
    return TRACK_PALETTE[h % len(TRACK_PALETTE)]


def ink_for(rgb):
    lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return (12, 14, 18) if lum > 140 else (255, 255, 255)


def lifted(rgb):
    """labels_v1 colour made legible on dark imagery: full value, 30 % white."""
    import colorsys
    h, s, v = colorsys.rgb_to_hsv(*(c / 255. for c in rgb))
    r, g, b = colorsys.hsv_to_rgb(h, s, max(v, 0.92))
    return tuple(int(round(255 * (0.7 * c + 0.3))) for c in (r, g, b))


def nice_ticks(lo, hi, log=True):
    if not log:
        span = hi - lo
        step = 10 ** math.floor(math.log10(span / 4))
        for m in (1, 2, 2.5, 5, 10):
            if span / (m * step) <= 6:
                step *= m
                break
        return [round(v, 6) for v in np.arange(math.ceil(lo / step) * step, hi + 1e-9, step)]
    for mults in ((1, 2, 5), (1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9)):
        out = [m * 10 ** k for k in range(-1, 6) for m in mults if lo <= m * 10 ** k <= hi]
        if len(out) >= 3:
            break
    if len(out) > 9:
        out = [v for v in out if ('%g' % v)[0] in '15']
    return out


def fmt_m(v):
    if v >= 1000:
        return '%g km' % round(v / 1000, 3)
    return '%g m' % round(v, 2)


def pretty_place(site):
    s = re.sub(r'^(ecology|newloc|demo|farm|pnoa|scene|city|test)_', '', site or '')
    s = re.sub(r'_(dem\d|classes.*|lanes.*|traffic.*|img\d)$', '', s)
    return ' '.join(w.capitalize() for w in s.split('_') if w)


def find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe(), 'imageio_ffmpeg'
    except Exception:
        pass
    p = shutil.which('ffmpeg')
    if p:
        return p, 'PATH'
    raise SystemExit('ffmpeg not found (install imageio-ffmpeg in the venv or put ffmpeg on PATH)')


# ------------------------------------------------------------------------------------------------ classes
def class_table():
    d = load_json(LABELS_JSON, {}) or {}
    return {c['name']: c for c in d.get('classes', [])}


def animal_classes(table):
    out = []
    for name, c in table.items():
        if any(str(c.get(k, '')).lower() in ('animal', 'animals', 'wildlife', 'fauna') for k in ANIMAL_FIELDS) or ANIMAL_RE.search(name):
            out.append(name)
    return out


def class_colour(name, table):
    if name in CLASS_COLOURS:
        return CLASS_COLOURS[name]
    c = table.get(name)
    if c and c.get('color'):
        return lifted(tuple(c['color']))
    return track_colour('class:' + name)


# ------------------------------------------------------------------------------------------------ run loading
def read_rows(path):
    with open(path, newline='', encoding='utf-8-sig') as fh:
        return list(csv.DictReader(fh))


def load_track_table(path, id_col='target_id', number_col=None, cls_override=None):
    """CSV with time_s, east/north/up, velocities -> {key: dict(id, cls, t, p, v)} (pandas for big crowd files)."""
    import pandas as pd
    df = pd.read_csv(path)
    if df.empty:
        return {}
    out = {}
    vu = 'velocity_up_mps' in df
    for key, sub in df.groupby(id_col, sort=False):
        sub = sub.sort_values('time_s')
        t = sub['time_s'].to_numpy(float)
        p = sub[['east_m', 'north_m', 'up_m']].to_numpy(float)
        v = np.stack([sub['velocity_east_mps'].to_numpy(float), sub['velocity_north_mps'].to_numpy(float),
                      sub['velocity_up_mps'].to_numpy(float) if vu else np.zeros(len(sub))], 1)
        if cls_override is not None:
            cls = cls_override(sub)
        else:
            cls = str(sub['class'].iloc[0]) if 'class' in sub else 'object'
        num = int(sub[number_col].iloc[0]) if number_col and number_col in sub else None
        out[str(key)] = dict(key=str(key), id=num, cls=cls, t=t, p=p, v=v)
    return out


def tracks_from_label_boxes(label_boxes, ftimes):
    """Fallback c): per instance track id, bottom centre of box3d_enu per label frame."""
    acc = {}
    for f, insts in label_boxes.items():
        for ins in insts:
            tid = ins.get('track_id')
            b3 = ins.get('box3d_enu')
            if not tid or not b3:
                continue
            c = np.array(b3['center'], float)
            ax = np.array(b3['axes'], float)
            half = np.array(b3['half'], float)
            k = int(np.argmax(np.abs(ax[:, 2])))
            bottom = c - np.sign(ax[k, 2]) * ax[k] * half[k]
            acc.setdefault(str(tid), []).append((ftimes[f], bottom, ins['class_name']))
    out = {}
    for key, rows in acc.items():
        rows.sort(key=lambda r: r[0])
        t = np.array([r[0] for r in rows])
        p = np.array([r[1] for r in rows])
        v = np.gradient(p, t, axis=0) if len(t) > 1 else np.zeros_like(p)
        out[key] = dict(key=key, id=None, cls=rows[-1][2], t=t, p=p, v=v)
    return out


def assign_ids(tracks):
    for i, key in enumerate(sorted(tracks)):
        if tracks[key].get('id') is None:
            tracks[key]['id'] = i + 1


def load_exporter(tdir, product, label_frames):
    """Track products of tools/track_export_v1.py -> (tracks, {frame: [(key, box xyxy)]}, description) or None."""
    tdir = Path(tdir)
    idx = load_json(tdir / 'index.json', {}) or {}
    prods = {p['product']: tdir / p['path'] for p in idx.get('products', []) if 'product' in p and 'path' in p}
    if product == 'sensor':
        csv_p = prods.get('csv_sensor', tdir / 'sensor/tracks_sensor_wgs84.csv')
        mot_p = prods.get('mot_sensor', tdir / 'sensor/mot_sensor.txt')
        coco_p = None
    else:
        csv_p = prods.get('csv_gt', tdir / 'tracks_gt_wgs84.csv')
        mot_p = prods.get('mot', tdir / 'mot/gt/gt.txt')
        coco_p = prods.get('coco', tdir / 'coco_video.json')
    if not Path(csv_p).exists():
        return None
    tracks = load_track_table(csv_p, 'target_id', 'track_number')
    by_num = {tr['id']: k for k, tr in tracks.items()}
    vis, used = {}, [str(Path(csv_p).relative_to(tdir)).replace('\\', '/')]
    if coco_p is not None and Path(coco_p).exists():
        coco = load_json(coco_p, {})
        img_frame = {im['id']: im.get('frame_id', im['id'] - 1) for im in coco.get('images', [])}
        for a in coco.get('annotations', []):
            key = a.get('target_id') or by_num.get(a.get('track_id'))
            if key not in tracks:
                continue
            if a.get('modal_bbox'):  # visible extent (the amodal bbox is the loose projected 3D box)
                box = [float(v) for v in a['modal_bbox']]
            else:
                x, y, w, h = a['bbox']
                box = [x, y, x + w - 1, y + h - 1]
            vis.setdefault(img_frame.get(a['image_id'], a['image_id'] - 1), []).append((key, box))
        used.append(str(Path(coco_p).relative_to(tdir)).replace('\\', '/'))
    elif Path(mot_p).exists():
        with open(mot_p, newline='') as fh:
            for r in csv.reader(fh):
                if len(r) < 6:
                    continue
                key = by_num.get(int(float(r[1])))
                if key is None:
                    continue
                x, y, w, h = (float(v) for v in r[2:6])
                vis.setdefault(int(float(r[0])) - 1, []).append((key, [x, y, x + w - 1, y + h - 1]))
        used.append(str(Path(mot_p).relative_to(tdir)).replace('\\', '/'))
    desc = 'track_export_v1 %s products (%s)' % ('SIMULATED tracker' if product == 'sensor' else 'ground-truth', ', '.join(used))
    return tracks, vis, desc, idx


def product_rows(idx, tdir):
    """Track products of the clip (tracks_v1/index.json) -> display rows dict(name, what, count, files, bytes), primary first."""
    if not idx:
        return []
    c = idx.get('counts') or {}
    prods = {p['product']: p for p in idx.get('products', []) if 'product' in p}

    def files(*keys):
        ks = [k for k in keys if k in prods]
        return [prods[k]['path'] for k in ks], sum(int(prods[k].get('bytes') or 0) for k in ks)

    def n(k):
        return '{:,}'.format(int(c.get(k) or 0))
    rows = []
    sim = 'sensor_tracks' in c
    if 'stanag4676_gt' in prods:
        fl, b = files('stanag4676_gt', 'stanag4676_sensor')
        rows.append(dict(name='STANAG 4676', what='NATO ISR track messages (XML)', short='%s tracks' % n('stanag4676_gt_tracks'),
                         count='%s GT tracks%s' % (n('stanag4676_gt_tracks'), (' + %s simulated-tracker tracks' % n('stanag4676_sensor_tracks')) if 'stanag4676_sensor' in prods else ''),
                         files=fl, bytes=b))
    if 'mpegts_stanag4609' in prods:
        fl, b = files('mpegts_stanag4609')
        rows.append(dict(name='STANAG 4609 MPEG-TS', what='H.264 video + synchronous MISB KLV', short='%s frames + KLV' % n('klv_packets'),
                         count='%s frames, one KLV packet each' % n('klv_packets'), files=fl, bytes=b))
    if 'klv_st0601' in prods or 'klv_st0903' in prods:
        fl, b = files('klv_st0601', 'klv_st0903', 'klv_st0903_sensor')
        rows.append(dict(name='MISB ST 0601 / 0903 KLV', what='platform + sensor metadata, VMTI targets', short='%s packets' % n('klv_packets'),
                         count='%s ST 0601 packets with nested ST 0903 VMTI' % n('klv_packets'), files=fl, bytes=b))
    if 'cot_gt' in prods:
        fl, b = files('cot_gt', 'cot_sensor')
        rows.append(dict(name='Cursor-on-Target', what='CoT XML events (TAK)', short='%s events' % n('cot_gt_events'),
                         count='%s GT events%s' % (n('cot_gt_events'), (' + %s simulated' % n('cot_sensor_events')) if 'cot_sensor' in prods else ''),
                         files=fl, bytes=b))
    if 'geojson_gt' in prods or 'csv_gt' in prods:
        fl, b = files('geojson_gt', 'csv_gt', 'geojson_sensor', 'csv_sensor')
        rows.append(dict(name='GeoJSON / CSV', what='WGS84 tracks (lat, lon, HAE, speed, course)', short='%s points' % n('gt_points'),
                         count='%s tracks, %s track points' % (n('gt_tracks'), n('gt_points')), files=fl, bytes=b))
    if any(k in prods for k in ('mot', 'kitti', 'coco')):
        fl, b = files('mot', 'kitti', 'coco', 'mot_sensor')
        rows.append(dict(name='MOT / KITTI / COCO', what='image-space tracking benchmarks', short='%s boxes' % n('image_boxes'),
                         count='%s boxes with track IDs' % n('image_boxes'), files=fl, bytes=b))
    if sim:
        for r in rows:
            r['simulated_tracker'] = True
    return rows


def fmt_bytes(b):
    return '%.1f MB' % (b / 1e6) if b >= 1e5 else '%.0f kB' % (b / 1e3)


def sensor_model(run):
    sj = load_json(run / 'sensor/sensor.json')
    if not sj:
        return None
    Kr = np.array(sj['render_intrinsics_row_major'], float).reshape(3, 3)
    Ko = np.array(sj['output_intrinsics_row_major'], float).reshape(3, 3)
    d = sj.get('distortion') or {}
    return dict(f_r=float(Kr[0, 0]), f_o=float(Ko[0, 0]), cx_r=float(Kr[0, 2]), cy_r=float(Kr[1, 2]), cx=float(Ko[0, 2]),
                cy=float(Ko[1, 2]), k1=float(d.get('k1', 0.)), k2=float(d.get('k2', 0.)), meta=sj)


def sensor_depth_index(sm, W, H):
    """Output (sensor) pixel -> nearest render pixel, exactly as tools/sensor_effects_v1.py resamples labels."""
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    xd, yd = (uu - sm['cx']) / sm['f_o'], (vv - sm['cy']) / sm['f_o']
    rd = np.hypot(xd, yd)
    if sm['k1'] or sm['k2']:
        ru = np.linspace(0, float(rd.max()) * 2.5, 16384)
        rdd = ru * (1 + sm['k1'] * ru ** 2 + sm['k2'] * ru ** 4)
        mono = np.concatenate([[True], np.diff(rdd) > 0])
        stop = np.argmin(mono) if not mono.all() else len(ru)
        r_u = np.interp(rd, rdd[:stop], ru[:stop])
        scale = np.where(rd > 1e-12, r_u / np.maximum(rd, 1e-12), 1.)
    else:
        scale = np.ones_like(rd)
    us, vs = sm['cx_r'] + xd * scale * sm['f_r'], sm['cy_r'] + yd * scale * sm['f_r']
    return (np.clip(np.rint(vs), 0, H - 1).astype(np.int32), np.clip(np.rint(us), 0, W - 1).astype(np.int32))


def frame_index_map(paths):
    out = {}
    for i, p in enumerate(paths):
        m = re.search(r'(\d+)$', p.stem)
        out[int(m.group(1)) if m else i] = p
    return out


def build_context(a):
    run = Path(a.run_dir).resolve()
    if (run / 'run').is_dir() and not (run / 'images').exists():
        run = run / 'run'
    clip_dir = run.parent
    meta = load_json(clip_dir / 'meta.json') or load_json(run / 'meta.json') or {}
    man = load_json(run / 'manifest.json', {}) or {}
    ie = man.get('image_export') or {}
    table = class_table()
    warnings = []

    # ---- frames / times
    rgb_dir = run / 'images/rgb'
    if not rgb_dir.exists():
        raise SystemExit('no RGB frames in %s' % rgb_dir)
    render_frames = frame_index_map(sorted(rgb_dir.glob('*.png')))
    first = Image.open(next(iter(render_frames.values())))
    Wr, Hr = first.size
    sm = None
    raw_dir, raw_kind = rgb_dir, 'render'
    if a.sensor != 'off' and (run / 'sensor/rgb').is_dir() and not a.rgb_dir:
        sm = sensor_model(run)
        if sm is not None:
            raw_dir, raw_kind = run / 'sensor/rgb', 'sensor'
    elif a.sensor == 'on' and not a.rgb_dir:
        warnings.append('--sensor on but the run has no sensor/ variant; using images/rgb')
    if a.rgb_dir:
        raw_dir = Path(a.rgb_dir)
        if not raw_dir.is_absolute() and not raw_dir.exists():
            raw_dir = run / a.rgb_dir
        raw_kind = 'alternative'
    raw_paths = sorted(p for p in raw_dir.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff'))
    raw_map = frame_index_map(raw_paths)
    if raw_kind == 'alternative' and not set(raw_map) & set(render_frames):
        raw_map = {f: raw_paths[i] for i, f in enumerate(sorted(render_frames)) if i < len(raw_paths)}
    Ws, Hs = Image.open(next(iter(raw_map.values()))).size
    frames_json = load_json(run / 'labels/frames.json', {}) or {}
    lab_frames = {int(f['frame']): f for f in frames_json.get('frames', [])}
    img_rows = read_rows(run / 'image_frames.csv') if (run / 'image_frames.csv').exists() else []
    open_t = {int(r['frame']): float(r['open_time_s']) for r in img_rows}
    exp = float(ie.get('exposure_s') or 0)
    fps_run = float(ie.get('frame_rate_hz') or 0) or float(meta.get('fps') or 0)
    if len(open_t) > 1:
        ts = np.array([open_t[k] for k in sorted(open_t)])
        fps_run = round(1.0 / float(np.median(np.diff(ts))), 3)
    fps_run = fps_run or 10.0
    flist = sorted(f for f in render_frames if f in raw_map)
    if a.start is not None:
        flist = [f for f in flist if f >= a.start]
    if a.end is not None:
        flist = [f for f in flist if f <= a.end]
    if not flist:
        raise SystemExit('no frames to compose')
    ftimes = {f: float(lab_frames[f]['time_s']) if f in lab_frames else open_t.get(f, f / fps_run) + exp / 2 for f in render_frames}

    # ---- classes
    pov = a.pov
    if pov == 'auto':
        rig = meta.get('rig', '')
        pov = 'drone' if rig.startswith('drone') else 'aerial' if rig.startswith('aerial') else \
            'satellite' if rig.startswith('satellite') or (run / 'satellite_video.json').exists() else 'ground'
    if a.classes:
        classes = [c.strip() for c in a.classes.split(',') if c.strip()]
    elif pov == 'satellite':
        classes = list(SATELLITE_CLASSES)
    else:
        classes = DYNAMIC_DEFAULT + [c for c in animal_classes(table) if c not in DYNAMIC_DEFAULT]
    cls_set = set(classes)
    ego = ((meta.get('rig_params') or {}).get('vehicle') or '') if meta.get('rig') == 'dashcam' else ''

    def is_ego(key):
        return bool(ego) and (key == ego or str(key).startswith(ego + '/'))

    # ---- labels boxes
    label_boxes = {}
    bdir = run / 'labels/boxes'
    if bdir.is_dir():
        for p in sorted(bdir.glob('*.json')):
            b = load_json(p, {}) or {}
            label_boxes[int(b.get('frame', int(p.stem)))] = b.get('instances', [])
    else:
        warnings.append('no labels/boxes: detections panel empty')

    def keep_det(ins):
        c = ins.get('class_name')
        if c not in cls_set or ins.get('modal_box') is None:
            return False
        if c == 'bicycle' and not (ins.get('track_id') or ins.get('parent')):
            return False
        if is_ego(ins.get('track_id') or '') or is_ego(ins.get('parent') or ''):
            return False
        x0, y0, x1, y1 = ins['modal_box']
        return max(x1 - x0 + 1, y1 - y0 + 1) >= a.min_box_px

    dets = {f: [dict(cls=i['class_name'], key=str(i.get('track_id') or 'inst_%s' % i.get('id')), box=list(map(float, i['modal_box'])),
                     box3d=i.get('box3d_enu'), pixels=i.get('pixels', 0)) for i in insts if keep_det(i)]
            for f, insts in label_boxes.items()}

    # ---- tracks
    tdir = Path(a.tracks_dir) if a.tracks_dir else run / 'tracks_v1'
    exp_res = load_exporter(tdir, a.track_product, lab_frames) if tdir.exists() else None
    track_index = None
    if exp_res is not None:
        tracks, vis_raw, track_source, track_index = exp_res
        track_source_kind = 'exporter_' + a.track_product
        if not vis_raw:
            warnings.append('exporter products without coco/mot: track association from labels boxes')
    else:
        if a.track_product == 'sensor':
            warnings.append('--track-product sensor needs tracks_v1/sensor products; using ground truth')
        tracks, vis_raw = {}, {}
        srcs = []
        if (run / 'tracks.csv').exists() and (run / 'tracks.csv').stat().st_size > 200:
            tracks.update(load_track_table(run / 'tracks.csv'))
            srcs.append('tracks.csv')
        if (run / 'crowd_tracks.csv').exists() and (run / 'crowd_tracks.csv').stat().st_size > 200:
            seen = {str(i.get('track_id')) for insts in label_boxes.values() for i in insts if i.get('track_id')}
            ct = load_track_table(run / 'crowd_tracks.csv',
                                  cls_override=lambda s: 'cyclist' if 'cyclist' in s and int(s['cyclist'].iloc[0]) else 'person')
            tracks.update({k: v for k, v in ct.items() if k in seen or not label_boxes})
            srcs.append('crowd_tracks.csv')
        lb = tracks_from_label_boxes(label_boxes, ftimes)
        extra = {k: v for k, v in lb.items() if k not in tracks and '/' not in k}
        if extra:
            srcs.append('labels box3d_enu (%d tracks without simulator state)' % len(extra))
        tracks.update(extra)
        assign_ids(tracks)
        track_source_kind = 'simulator_state' if any(x.endswith('.csv') for x in srcs) else 'labels' if srcs else 'none'
        track_source = ' + '.join(srcs) + ' (projected with labels/frames.json cameras)' if srcs else 'none'
        if not tracks:
            track_source_kind, track_source = 'none', 'none'
    # association: image boxes per frame for the track panel
    vis = {}
    for f in flist:
        rows = []
        if vis_raw:
            src_rows = vis_raw.get(f, [])
        else:
            src_rows = []
            for ins in label_boxes.get(f, []):
                tid = str(ins.get('track_id') or '')
                if tid in tracks and ins.get('amodal_box') is not None:
                    src_rows.append((tid, list(map(float, ins.get('modal_box') or ins['amodal_box']))))
        for key, box in src_rows:
            tr = tracks.get(key)
            if tr is None or is_ego(key):
                continue
            # class: label class of the associated instance when it differs (crowd walk -> rider), else track class
            if tr['cls'] not in cls_set and not (tr['cls'] == 'cyclist' and 'rider' in cls_set):
                continue
            if max(box[2] - box[0] + 1, box[3] - box[1] + 1) < a.min_box_px:
                continue
            rows.append((key, box))
        vis[f] = rows
    used_keys = {k for rows in vis.values() for k, _ in rows}
    tracks = {k: tracks[k] for k in used_keys}

    # ---- depth range
    depth_dir = run / 'labels/frames'
    dsamp = []
    if depth_dir.is_dir():
        for f in flist[:: max(1, len(flist) // 8)][:8]:
            p = depth_dir / ('%06d.npz' % f)
            if p.exists():
                with np.load(p) as z:
                    d = z['depth_m']
                d = d[np.isfinite(d) & (d > 0)]
                if d.size:
                    dsamp.append(d[:: max(1, d.size // 200000)])
    if dsamp:
        allv = np.concatenate(dsamp)
        dmin, dmax = float(np.percentile(allv, 1)), float(np.percentile(allv, 99.5))
        if dmax / max(dmin, 1e-3) >= 4:   # log scale: near and far both legible
            dmin, dmax, dlog = max(0.3, dmin * 0.9), dmax * 1.1, True
        else:                             # narrow range (nadir / survey views): linear relief
            pad = max(0.5, 0.05 * (dmax - dmin))
            dmin, dmax, dlog = max(0.1, dmin - pad), dmax + pad, False
    else:
        dmin, dmax, dlog = 1.0, 1000.0, True
        warnings.append('no depth npz: depth panel unavailable')

    # ---- text
    loc = meta.get('location') or {}
    cond = meta.get('conditions') or {}
    place = pretty_place(meta.get('site') or man.get('scene') or run.parent.name)
    title = a.title or ('%s%s' % (place, (', ' + loc['country']) if loc.get('country') else ''))
    rig_txt = (meta.get('rig') or '').replace('_', ' ')
    cam = (meta.get('camera') or {}).get('kind') or (meta.get('camera') or {}).get('model') or ''
    wx = cond.get('precipitation') if cond.get('precipitation') not in (None, 'none') else cond.get('cloud')
    cam_parts = [c.strip() for c in cam.split(',') if c.strip()]
    if cam_parts and set(cam_parts[0].lower().split()) & set(rig_txt.lower().split()):
        cam_parts = cam_parts[1:]
    sub = ' \u00b7 '.join(x for x in [rig_txt, cam_parts[0] if cam_parts else '', ' '.join(x for x in (cond.get('time_of_day'), wx) if x),
                                      '%dx%d @ %g fps' % (Ws, Hs, round(fps_run, 2))] if x)
    utc_text = man.get('environment_utc') or cond.get('utc') or ''
    utc0 = None
    if utc_text[:4].isdigit():
        try:
            utc0 = dt.datetime.strptime(utc_text[:19], '%Y-%m-%dT%H:%M:%S')
            if len(utc_text) > 20 and utc_text[19] == '.':
                utc0 += dt.timedelta(seconds=float('0' + utc_text[19:].rstrip('Z')))
        except ValueError:
            utc0 = None
    sensor_txt = None
    if raw_kind == 'sensor' and sm:
        ap = sm['meta'].get('applied') or {}
        sensor_txt = '%s: %s' % (sm['meta'].get('camera_model', 'sensor'), ', '.join(k.replace('_', ' ') for k, v in ap.items() if v) or 'none')

    camm = meta.get('camera') or {}
    camera_rows = []
    if camm.get('model'):
        camera_rows.append(('model', camm['model']))
    if camm.get('hfov_deg'):
        camera_rows.append(('h-fov', '%.1f\u00b0' % camm['hfov_deg']))
    ex = cond.get('exposure') or {}
    if ex.get('exposure_s'):
        camera_rows.append(('shutter', '1/%d s' % round(1 / ex['exposure_s'])))
    if ex.get('iso'):
        camera_rows.append(('ISO', '%g' % ex['iso']))
    if sm and raw_kind == 'sensor':
        ap = sm['meta'].get('applied') or {}
        camera_rows.append(('effects', ' + '.join({'distortion': 'lens', 'vignetting': 'vignette', 'rolling_shutter': 'RS'}.get(k, k) for k, v in ap.items() if v) or 'ideal'))
    mid = [lab_frames[f] for f in flist if f in lab_frames]
    if mid:
        M0 = np.array(mid[len(mid) // 2]['world_to_camera'], float)
        camera_rows.append(('pitch', '%.0f\u00b0' % math.degrees(math.asin(max(-1., min(1., M0[2, 2]))))))
    # legend: classes present over the clip (stable, no flicker)
    det_counts, det_tracks = {}, {}
    for f in flist:
        for d in dets.get(f, []):
            det_counts[d['cls']] = det_counts.get(d['cls'], 0) + 1
            det_tracks.setdefault(d['cls'], set()).add(d['key'])
    trk_counts = {}
    for k, tr in tracks.items():
        trk_counts[tr['cls']] = trk_counts.get(tr['cls'], 0) + 1
    legend = sorted(set(det_counts) | set(trk_counts), key=lambda c: (-len(det_tracks.get(c, ())) - trk_counts.get(c, 0), c))

    ctx = dict(run=str(run), clip=meta.get('clip_id') or (run.name if run.parent.name == 'Runs' else run.parent.name), meta_rig=meta.get('rig', ''), pov=pov,
               flist=flist, ftimes=ftimes, raw_map={f: str(p) for f, p in raw_map.items()}, raw_kind=raw_kind,
               render_size=(Wr, Hr), src_size=(Ws, Hs), sm=sm and {k: v for k, v in sm.items() if k != 'meta'},
               depth_index=sensor_depth_index(sm, Wr, Hr) if (sm and raw_kind == 'sensor') else None,
               cams={f: (np.array(lab_frames[f]['intrinsics'], float), np.array(lab_frames[f]['world_to_camera'], float))
                     for f in flist if f in lab_frames},
               has=dict(semantic=(run / 'labels/semantic').is_dir(), instance=(run / 'labels/instance').is_dir(),
                        boxes=bool(label_boxes), depth=bool(dsamp)),
               depth_dir=str(depth_dir), dlog=dlog, dmin=dmin, dmax=dmax, dets={f: dets.get(f, []) for f in flist}, vis=vis,
               tracks=tracks, track_source=track_source, track_source_kind=track_source_kind,
               class_colours={c: class_colour(c, table) for c in set(legend) | cls_set}, legend=legend,
               legend_counts={c: len(det_tracks.get(c, ())) or trk_counts.get(c, 0) for c in legend},
               title=title, subtitle=sub, footer=a.footer, utc0=utc0, fps_run=fps_run, trail_s=a.trail_s, arrow_s=a.arrow_s,
               boxes3d=a.boxes3d, label_mode=a.label_mode, sensor_txt=sensor_txt, n_frames=len(flist), last_frame=max(render_frames),
               total_tracks=len(tracks), size=a.size, max_tags=a.max_tags, camera_rows=camera_rows, grid=not a.no_grid, singles=a.singles,
               products=product_rows(track_index, tdir if exp_res is not None else None))
    info = dict(run=str(run), meta=meta, manifest_utc=utc_text, classes=classes, warnings=warnings, track_index=track_index,
                det_counts=det_counts, det_tracks={c: len(v) for c, v in det_tracks.items()}, trk_counts=trk_counts,
                raw_dir=str(raw_dir), tracks_dir=str(tdir) if exp_res is not None else None)
    return ctx, info


# ------------------------------------------------------------------------------------------------ geometry
def project(cam, P):
    """ENU points (N,3) -> render pixels (N,2), view z (N,)."""
    K, M = cam
    c = P @ M[:, :3].T + M[:, 3]
    z = c[:, 2]
    zs = np.where(z > 1e-6, z, 1e-6)
    return np.stack([K[0, 0] * c[:, 0] / zs + K[0, 2], K[1, 1] * c[:, 1] / zs + K[1, 2]], 1), z


class View:
    """Render pixel -> panel overlay pixel (sensor distortion, alternative raster scale, letterbox, supersampling)."""

    def __init__(self, ctx, rect, ss):
        self.sm = ctx['sm'] if ctx['raw_kind'] == 'sensor' else None
        Wr, Hr = ctx['render_size']
        Ws, Hs = ctx['src_size']
        self.ax, self.ay = Ws / Wr, Hs / Hr
        ox, oy, iw, ih = rect
        self.ox, self.oy, self.kx, self.ky, self.ss = ox, oy, iw / Ws, ih / Hs, ss
        self.scale = min(iw / Ws, ih / Hs) * Ws / Wr * ss  # panel overlay px per render px

    def __call__(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 2)
        u, v = uv[:, 0], uv[:, 1]
        if self.sm:
            s = self.sm
            xu, yu = (u - s['cx_r']) / s['f_r'], (v - s['cy_r']) / s['f_r']
            r2 = xu * xu + yu * yu
            g = 1 + s['k1'] * r2 + s['k2'] * r2 * r2
            u, v = s['cx'] + s['f_o'] * xu * g, s['cy'] + s['f_o'] * yu * g
        return np.stack([(self.ox + (u + .5) * self.ax * self.kx) * self.ss - .5, (self.oy + (v + .5) * self.ay * self.ky) * self.ss - .5], 1)

    def box(self, b):
        x0, y0, x1, y1 = b
        if self.sm:
            xs, ys = np.linspace(x0, x1, 3), np.linspace(y0, y1, 3)
            pts = np.array([(x, y) for x in xs for y in ys])
            q = self(pts)
            return [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]
        q = self([(x0 - .5, y0 - .5), (x1 + .5, y1 + .5)])
        return [q[0, 0], q[0, 1], q[1, 0], q[1, 1]]


def fit_rect(x, y, w, h, sw, sh):
    s = min(w / sw, h / sh)
    iw, ih = int(round(sw * s)), int(round(sh * s))
    return x + (w - iw) // 2, y + (h - ih) // 2, iw, ih


def interp_state(tr, t):
    ts = tr['t']
    if len(ts) == 0 or t < ts[0] - 0.06 or t > ts[-1] + 0.06:
        return None, None
    if len(ts) == 1:
        return tr['p'][0], tr['v'][0]
    i = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1))
    w = float(np.clip((t - ts[i - 1]) / max(1e-9, ts[i] - ts[i - 1]), 0, 1))
    return tr['p'][i - 1] * (1 - w) + tr['p'][i] * w, tr['v'][i - 1] * (1 - w) + tr['v'][i] * w


# ------------------------------------------------------------------------------------------------ drawing
class Labeler:
    """Greedy non-overlapping tag placement."""

    def __init__(self, bounds, reserved=()):
        self.rects = list(reserved)
        self.obstacles = []
        self.bounds = bounds

    @staticmethod
    def _hit(r, q):
        return not (r[2] <= q[0] or r[0] >= q[2] or r[3] <= q[1] or r[1] >= q[3])

    def free(self, r, own=None):
        x0, y0, x1, y1 = self.bounds
        if r[0] < x0 or r[1] < y0 or r[2] > x1 or r[3] > y1:
            return False
        if any(self._hit(r, q) for q in self.rects):
            return False
        return not any(self._hit(r, q) for q in self.obstacles if q is not own)

    def place(self, cands, own=None):
        for r in cands:
            if self.free(r, own):
                self.rects.append(r)
                return r
        return None


def pill(draw, xy, text, f, bg, fg, pad, radius=None):
    x, y = xy
    tw, th, toff = text_size(draw, text, f)
    r = [x, y, x + tw + 2 * pad[0], y + th + 2 * pad[1]]
    draw.rounded_rectangle(r, radius=radius if radius is not None else (r[3] - r[1]) * 0.3, fill=bg)
    draw.text((x + pad[0], y + pad[1] - toff), text, font=f, fill=fg)
    return r


def tag_rect(draw, text, f, pad):
    tw, th, _ = text_size(draw, text, f)
    return tw + 2 * pad[0], th + 2 * pad[1]


def draw_tag(draw, lab, anchor_box, text, f, bg, fg, pad, force=False, leader=None, U=1.0):
    """Tag above / below / beside the box; with `leader` (RGBA) also offset positions on two rings around the box,
    joined to it by a thin leader line (dense scenes: parked cars, small aerial targets). Skipped when every candidate
    overlaps another tag or object (unless force)."""
    w, h = tag_rect(draw, text, f, pad)
    x0, y0, x1, y1 = anchor_box
    cands = [(x0, y0 - h - 2), (x0, y1 + 2), (x1 - w, y0 - h - 2), (x1 + 3, y0), (x0 - w - 3, y0)]
    rects = [(cx, cy, cx + w, cy + h) for cx, cy in cands]
    n_adj = len(rects)
    if leader is not None:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
        for dist in (16 * U, 38 * U, 64 * U):
            for ang in (-60, -120, -30, -150, 60, 120, 0, 180, -90, 90):
                dx, dy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
                tx = cx + dx * (hx + dist + w / 2)
                ty = cy + dy * (hy + dist + h / 2)
                rects.append((tx - w / 2, ty - h / 2, tx + w / 2, ty + h / 2))
    r = lab.place(rects, own=anchor_box)
    if r is None and force:
        r = rects[0]
        lab.rects.append(r)
    if r is None:
        return False
    if leader is not None and rects.index(r) >= n_adj:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        px, py = min(max(cx, r[0]), r[2]), min(max(cy, r[1]), r[3])   # nearest point of the tag
        L = math.hypot(px - cx, py - cy)
        if L > 1e-3:
            e = max(x1 - x0, y1 - y0) / 2 + 2 * U   # start just outside the object marker
            sx, sy = cx + (px - cx) / L * min(e, L), cy + (py - cy) / L * min(e, L)
            draw.line([(sx, sy), (px, py)], fill=leader, width=max(1, int(round(1.0 * U))))
    pill(draw, (r[0], r[1]), text, f, bg, fg, pad, radius=h * 0.28)
    return True


def colourise_depth(depth, dmin, dmax, lut, log=True):
    d = np.asarray(depth, np.float32)
    sky = ~np.isfinite(d) | (d <= 0)
    dc = np.where(sky, dmax, np.clip(d, dmin, dmax))
    if log:
        x = (np.log(dc) - math.log(dmin)) / (math.log(dmax) - math.log(dmin))
    else:
        x = (dc - dmin) / (dmax - dmin)
    idx = np.clip((x * 255).astype(np.int32), 0, 255)
    img = lut[idx]
    img[sky] = SKY_DEPTH
    return img


_LUT = None


def turbo_lut():
    global _LUT
    if _LUT is None:
        try:
            from matplotlib import colormaps
            _LUT = (colormaps['turbo'](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
        except Exception:  # Google turbo polynomial approximation
            x = np.linspace(0, 1, 256)
            r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))
            g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))
            b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))
            _LUT = (np.clip(np.stack([r, g, b], 1), 0, 1) * 255).astype(np.uint8)
    return _LUT


CTX = None


def _init(ctx):
    global CTX
    CTX = ctx


def load_raw(ctx, f, size):
    im = Image.open(ctx['raw_map'][f]).convert('RGB')
    return im.resize(size, Image.LANCZOS if size[0] < im.size[0] else Image.BICUBIC)


def load_depth(ctx, f):
    p = Path(ctx['depth_dir']) / ('%06d.npz' % f)
    if not p.exists():
        return None
    with np.load(p) as z:
        d = z['depth_m']
    if ctx['depth_index'] is not None:
        ri, rj = ctx['depth_index']
        d = d[ri, rj]
    return d


def render_panel(ctx, kind, f, w, h, u, cache):
    """One panel (w x h) for frame f -> PIL RGB. u = UI unit (px per 1080p px)."""
    Ws, Hs = ctx['src_size']
    rect = fit_rect(0, 0, w, h, Ws, Hs)
    ox, oy, iw, ih = rect
    canvas = Image.new('RGB', (w, h), PANEL_BG)
    if kind == 'depth':
        if 'depth' not in cache:
            cache['depth'] = load_depth(ctx, f)
        d = cache['depth']
        if d is None:
            dr = ImageDraw.Draw(canvas)
            dr.text((w / 2, h / 2), 'depth unavailable', font=font('regular', 20 * u), fill=TEXT_DIM, anchor='mm')
            return canvas
        img = Image.fromarray(colourise_depth(d, ctx['dmin'], ctx['dmax'], turbo_lut(), ctx['dlog']))
        canvas.paste(img.resize((iw, ih), Image.BILINEAR), (ox, oy))
    else:
        key = ('raw', iw, ih)
        if key not in cache:
            cache[key] = load_raw(ctx, f, (iw, ih))
        img = cache[key]
        if kind == 'tracks':
            img = Image.blend(img.convert('L').convert('RGB'), img, 0.55).point(lambda x: int(x * 0.72))
        elif kind == 'boxes':
            img = img.point(lambda x: int(x * 0.88))
        canvas.paste(img, (ox, oy))
    if kind == 'raw':
        return canvas
    ov = Image.new('RGBA', (w * SS, h * SS), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, 'RGBA')
    view = View(ctx, rect, SS)
    U = u * SS
    reserved = [(0, 0, 250 * U, 50 * U), (w * SS - 330 * U, 0, w * SS, 50 * U)] if cache.get('grid_mode') else \
        [(0, 0, w * SS, 130 * U)]
    lab = Labeler((ox * SS, oy * SS, (ox + iw) * SS, (oy + ih) * SS), reserved)
    if kind == 'tracks':
        draw_tracks(ctx, f, dr, view, lab, U, cache)
    elif kind == 'boxes':
        draw_boxes(ctx, f, dr, view, lab, U)
    elif kind == 'depth':
        draw_depth_scale(ctx, dr, (ox * SS, oy * SS, (ox + iw) * SS, (oy + ih) * SS), U)
    ov = ov.resize((w, h), Image.LANCZOS)
    canvas = canvas.convert('RGBA')
    canvas.alpha_composite(ov)
    return canvas.convert('RGB')


def tag_font(U):
    return font('semibold', 13 * U)


def draw_tracks(ctx, f, dr, view, lab, U, cache):
    cam = ctx['cams'].get(f)
    t = ctx['ftimes'][f]
    rows = ctx['vis'].get(f, [])
    trail_s = ctx['trail_s']
    items = []
    for key, box in rows:
        tr = ctx['tracks'][key]
        col = track_colour(key)
        pb = view.box(box)
        items.append((key, tr, col, pb))
    # trails first (under everything), oldest segments first
    if cam is not None:
        for key, tr, col, pb in items:
            ts = tr['t']
            sel = (ts >= t - trail_s) & (ts < t)
            p_now, _ = interp_state(tr, t)
            P = tr['p'][sel]
            T = ts[sel]
            if p_now is not None:
                P = np.vstack([P, p_now[None]])
                T = np.append(T, t)
            if len(P) < 2:
                continue
            uv, z = project(cam, P)
            q = view(uv)
            n = len(q)
            small = max(pb[2] - pb[0], pb[3] - pb[1]) < 12 * U   # aerial / distant target: hairline trail
            for i in range(n - 1):
                if z[i] < 0.3 or z[i + 1] < 0.3 or not np.all(np.abs(q[i:i + 2]) < 1e5):
                    continue
                age = (t - T[i + 1]) / trail_s
                a = max(0.0, 1 - age) ** 1.3
                if a <= 0.02:
                    continue
                if small:
                    wdt = max(1, int(round((0.7 + 1.2 * a) * U)))
                    alpha = int(30 + 190 * a)
                else:
                    wdt = max(1, int(round((1.2 + 2.6 * a) * U)))
                    alpha = int(40 + 215 * a)
                dr.line([tuple(q[i]), tuple(q[i + 1])], fill=col + (alpha,), width=wdt, joint='curve')
    fsz = tag_font(U)
    pad = (int(5 * U), int(2.5 * U))
    # boxes as corner brackets + current point + velocity arrow
    order = sorted(items, key=lambda it: -((it[3][2] - it[3][0]) * (it[3][3] - it[3][1])))
    for key, tr, col, pb in order:
        x0, y0, x1, y1 = pb
        bw, bh = x1 - x0, y1 - y0
        lw = max(1, int(round(1.6 * U)))
        tiny = max(bw, bh) < 12 * U
        if tiny:  # reticle ring around small (aerial / distant) objects; stationary ones (parked cars) fainter
            _, v0 = interp_state(tr, t)
            moving = v0 is not None and math.hypot(v0[0], v0[1]) > 0.5
            cxp, cyp, rr = (x0 + x1) / 2, (y0 + y1) / 2, max(bw, bh) / 2 + (3 if moving else 2) * U
            dr.ellipse([cxp - rr, cyp - rr, cxp + rr, cyp + rr], outline=col + ((235,) if moving else (150,)),
                       width=max(1, int(round((1.3 if moving else 0.9) * U))))
        else:
            c = max(3 * U, min(bw, bh) * 0.28)
            for (sx, sy, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
                dr.line([(sx, sy + dy * c), (sx, sy), (sx + dx * c, sy)], fill=col + (235,), width=lw, joint='curve')
        if cam is None:
            continue
        p, v = interp_state(tr, t)
        if p is None:
            continue
        uv, z = project(cam, p[None])
        if z[0] < 0.3:
            continue
        q = view(uv)[0]
        sp = float(math.hypot(v[0], v[1]))
        size = max(pb[2] - pb[0], pb[3] - pb[1])
        if sp > 0.5 and size >= 10 * U:
            uv2, z2 = project(cam, (p + v * ctx['arrow_s'])[None])
            if z2[0] > 0.3:
                q2 = view(uv2)[0]
                d = q2 - q
                L = float(np.hypot(*d))
                if L > 1e-3:
                    Lc = float(np.clip(L, 12 * U, max(16 * U, min(70 * U, 1.5 * size))))
                    d = d / L * Lc
                    tip = q + d
                    dr.line([tuple(q), tuple(tip)], fill=(255, 255, 255, 235), width=max(1, int(round(1.8 * U))))
                    nrm = np.array([-d[1], d[0]]) / Lc
                    hl = 6 * U
                    back = tip - d / Lc * hl
                    dr.polygon([tuple(tip), tuple(back + nrm * hl * 0.55), tuple(back - nrm * hl * 0.55)], fill=(255, 255, 255, 240))
        r = 3.2 * U if not tiny else 1.6 * U
        dr.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=col + (255,), outline=(10, 12, 16, 255),
                   width=max(1, int(U * (1 if not tiny else 0.6))))
    # tags: priority classes (aircraft, vessels) always, then moving tracks (fastest first), then stationary ones
    # (largest first); tags avoid other objects' boxes (leader lines when displaced), at most max_tags, and small
    # targets get no tag when one was already placed near them (dense parking rows: a representative subset)
    lab.obstacles = [it[3] for it in order]
    mode = ctx['label_mode']
    if mode == 'none':
        return
    ranked = []
    for key, tr, col, pb in order:
        p, v = interp_state(tr, t)
        sp = float(math.hypot(v[0], v[1])) if v is not None else 0.
        pri = tr['cls'] in PRIORITY_TAG_CLASSES
        ranked.append(((0 if pri else 1 if sp > 1.0 else 2, -sp if not pri else 0., -(pb[2] - pb[0]) * (pb[3] - pb[1])),
                       key, tr, col, pb, v, pri))
    ranked.sort(key=lambda r: r[0])
    placed = 0
    anchors = []
    for _, key, tr, col, pb, v, pri in ranked:
        if placed >= ctx['max_tags'] and not pri:
            break
        bh_px = (pb[3] - pb[1]) / U
        size = max(pb[2] - pb[0], pb[3] - pb[1])
        cxy = ((pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2)
        if not pri and size < 40 * U and any(math.hypot(cxy[0] - a[0], cxy[1] - a[1]) < 70 * U for a in anchors):
            continue
        sp = float(math.hypot(v[0], v[1])) * 3.6 if v is not None else None
        ident = '#%s' % tr['id'] if tr.get('id') is not None else key
        full = '%s %s%s' % (ident, tr['cls'], (' \u00b7 %.0f km/h' % sp) if sp is not None and sp >= 1. else '')
        if mode == 'id' or (mode == 'auto' and bh_px < 14 and not pri):
            text = ident
        else:
            text = full
        if mode == 'auto' and bh_px < 5 and len(order) > 25 and not pri and len(anchors) >= 12:
            continue
        ok = draw_tag(dr, lab, pb, text, fsz, col + (225,), ink_for(col) + (255,), pad, leader=col + (210,), U=U)
        if not ok and pri:   # aircraft / vessels always get at least their ID
            ok = draw_tag(dr, lab, pb, ident, fsz, col + (225,), ink_for(col) + (255,), pad, force=True, leader=col + (210,), U=U)
        if ok:
            anchors.append(cxy)
            placed += 1


def draw_boxes(ctx, f, dr, view, lab, U):
    cam = ctx['cams'].get(f)
    dets = sorted(ctx['dets'].get(f, []), key=lambda d: -(d['box'][2] - d['box'][0]) * (d['box'][3] - d['box'][1]))
    lw = max(1, int(round(1.7 * U)))
    if ctx['boxes3d'] and cam is not None:
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(signs[i] != signs[j]) == 1]
        for d in dets:
            b3 = d.get('box3d')
            if not b3:
                continue
            c = np.array(b3['center'], float)
            ax = np.array(b3['axes'], float)
            half = np.array(b3['half'], float)
            P = c + (signs * half) @ ax
            uv, z = project(cam, P)
            if np.any(z < 0.3):
                continue
            q = view(uv)
            col = ctx['class_colours'].get(d['cls'], (255, 255, 255))
            for i, j in edges:
                dr.line([tuple(q[i]), tuple(q[j])], fill=col + (150,), width=max(1, int(round(1.1 * U))))
    for d in dets:
        col = ctx['class_colours'].get(d['cls'], (255, 255, 255))
        pb = view.box(d['box'])
        dr.rectangle(pb, outline=col + (245,), width=lw)
    fsz = font('semibold', 12 * U)
    pad = (int(4 * U), int(2 * U))
    lab.obstacles = [view.box(d['box']) for d in dets]
    placed = 0
    for d in dets:
        if placed >= ctx['max_tags']:
            break
        col = ctx['class_colours'].get(d['cls'], (255, 255, 255))
        pb = view.box(d['box'])
        if ctx['label_mode'] == 'none' or (pb[3] - pb[1]) / U < 9:
            continue
        own = next((q for q in lab.obstacles if q == pb), None)
        placed += draw_tag(dr, lab, own or pb, d['cls'], fsz, col + (220,), ink_for(col) + (255,), pad)


def draw_depth_scale(ctx, dr, img_rect, U):
    x0, y0, x1, y1 = img_rect
    dmin, dmax = ctx['dmin'], ctx['dmax']
    bw = 16 * U
    bh = min((y1 - y0) - 70 * U, 300 * U)
    f = font('semibold', 12 * U)
    log = ctx['dlog']
    ticks = nice_ticks(dmin, dmax, log)
    lw = max(text_size(dr, fmt_m(v), f)[0] for v in ticks) if ticks else 40 * U
    bx1 = x1 - 14 * U
    bx0 = bx1 - bw - 8 * U - lw - 10 * U
    by0 = y0 + (y1 - y0 - bh) / 2 + 10 * U
    by1 = by0 + bh
    dr.rounded_rectangle([bx0, by0 - 30 * U, bx1, by1 + 12 * U], radius=8 * U, fill=(8, 10, 14, 228))
    hf = font('semibold', 11 * U)
    dr.text(((bx0 + bx1) / 2, by0 - 17 * U), 'depth (log)' if log else 'depth', font=hf, fill=TEXT + (255,), anchor='mm')
    lut = turbo_lut()
    gx0 = bx1 - 8 * U - bw
    n = max(2, int(round(bh)))
    col = lut[np.round(np.linspace(255, 0, n)).astype(int)]  # far at top
    grad = Image.fromarray(np.ascontiguousarray(np.repeat(col[:, None, :], max(1, int(round(bw))), 1))).convert('RGBA')
    dr._image.paste(grad, (int(round(gx0)), int(round(by0))))
    dr.rectangle([gx0, by0, gx0 + bw, by1], outline=(255, 255, 255, 120), width=max(1, int(U * 0.8)))
    tf = (lambda v: math.log(v)) if log else (lambda v: v)
    lmin, lmax = tf(dmin), tf(dmax)
    last = None
    for v in ticks:
        y = by1 - (tf(v) - lmin) / (lmax - lmin) * bh
        if last is not None and abs(last - y) < 15 * U:
            continue
        last = y
        dr.line([(gx0 - 5 * U, y), (gx0, y)], fill=(255, 255, 255, 230), width=max(1, int(U)))
        dr.text((gx0 - 8 * U, y), fmt_m(v), font=f, fill=TEXT + (255,), anchor='rm')


# ------------------------------------------------------------------------------------------------ layout
STACK_ASPECT = 2.0   # 2-panel POVs: sources at least this wide (SkySat 2560x1080) stack vertically, else side by side
AUTO_2P_WIDTH = 2560  # 2-panel POVs: output width when --size is not given (height follows the content)


def ui_unit(ctx, W, H):
    return min(W / 1920., H / 1080.) if ctx['layout'] == 'grid' else W / 1920.


def frame_metrics(u):
    return int(round(10 * u)), int(round(64 * u)), int(round(34 * u))


def strip_height(ctx, u):
    """Info strip under side-by-side panels: CLASSES | TRACKS | TRACK PRODUCTS (2 columns) | GROUND TRUTH."""
    n_leg = len(ctx['legend'])
    leg_rows = n_leg if n_leg <= 6 else math.ceil(n_leg / 2)
    prod_rows = math.ceil(len(ctx['products']) / 2)
    body = max(leg_rows * 22, 4 * 21, prod_rows * 38, 3 * 19)
    return int(round((16 + 24 + body + 12) * u))


def choose_layout(ctx, explicit_size):
    """grid (4 panels, 2x2 + sidebar) | stack (2 panels one above the other + compact sidebar; wide sources) |
    row (2 panels side by side + info strip below). Without --size the 2-panel canvas is sized to its content."""
    Ws, Hs = ctx['src_size']
    n = len(ctx['grid_panels'])
    lay = ctx.get('layout_req', 'auto')
    if lay == 'auto':
        lay = 'grid' if n == 4 else ('stack' if Ws / Hs >= STACK_ASPECT else 'row')
    ctx['layout'] = lay
    if explicit_size or lay == 'grid':
        return explicit_size or (1920, 1080)
    W = AUTO_2P_WIDTH
    u = W / 1920.
    g, title_h, footer_h = frame_metrics(u)
    if lay == 'stack':
        pw = W - int(round(SIDE_W_STACK * u)) - 3 * g
        H = title_h + footer_h + 3 * g + 2 * (pw * Hs / Ws)
    else:
        pw = (W - 3 * g) / 2
        H = title_h + footer_h + 3 * g + pw * Hs / Ws + strip_height(ctx, u)
    return W, int(math.ceil(H / 8.)) * 8


SIDE_W_STACK = 260


def layout(ctx):
    W, H = ctx['size']
    u = ui_unit(ctx, W, H)
    g, title_h, footer_h = frame_metrics(u)
    Ws, Hs = ctx['src_size']
    L = dict(u=u, g=g, title_h=title_h, footer_h=footer_h, side=None, strip=None)
    if ctx['layout'] == 'stack':
        side_w = int(round(SIDE_W_STACK * u))
        avail_w = W - side_w - 3 * g
        avail_h = H - title_h - footer_h - 3 * g
        s = min(avail_w / Ws, avail_h / 2 / Hs)
        pw, ph = int(Ws * s) // 2 * 2, int(Hs * s) // 2 * 2
        gx = g + (avail_w - pw) // 2
        gy = title_h + g + (avail_h - 2 * ph) // 2
        L['rects'] = [(gx, gy, pw, ph), (gx, gy + ph + g, pw, ph)]
        sx = gx + pw + g
        L['side'] = (sx, gy, W - sx - g, 2 * ph + g)
        return L
    if ctx['layout'] == 'row':
        sh = strip_height(ctx, u)
        avail_w = W - 3 * g
        avail_h = H - title_h - footer_h - sh - 3 * g
        s = min(avail_w / 2 / Ws, avail_h / Hs)
        pw, ph = int(Ws * s) // 2 * 2, int(Hs * s) // 2 * 2
        gx = (W - 2 * pw - g) // 2
        gy = title_h + g + (avail_h - ph) // 2
        L['rects'] = [(gx, gy, pw, ph), (gx + pw + g, gy, pw, ph)]
        L['strip'] = (gx, gy + ph + g, 2 * pw + g, sh)
        return L
    side_w = int(round(250 * u))
    avail_w = W - side_w - 3 * g
    avail_h = H - title_h - footer_h - 3 * g
    pw = avail_w / 2
    ph = (avail_h - g) / 2
    s = min(pw / Ws, ph / Hs)
    pw, ph = int(Ws * s) // 2 * 2, int(Hs * s) // 2 * 2
    gx = g
    side_x = gx + 2 * pw + 2 * g
    gy = title_h + g + (avail_h - 2 * ph - g) // 2
    L['rects'] = [(gx, gy, pw, ph), (gx + pw + g, gy, pw, ph), (gx, gy + ph + g, pw, ph), (gx + pw + g, gy + ph + g, pw, ph)]
    L['side'] = (side_x, gy, W - side_x - g, 2 * ph + g)
    return L


def caption(ctx, kind):
    if kind == 'tracks' and ctx['track_source_kind'] == 'exporter_sensor':
        return 'Tracks (simulated tracker)'
    return CAPTIONS[kind]


def timecode(ctx, f):
    t = ctx['ftimes'][f]
    a = 't +%05.2f s  \u00b7  frame %d / %d' % (t, f, ctx['last_frame'])
    b = None
    if ctx['utc0'] is not None:
        tt = ctx['utc0'] + dt.timedelta(seconds=t)
        b = tt.strftime('%Y-%m-%d %H:%M:%S.') + '%02d UTC' % (tt.microsecond // 10000)
    return a, b


def draw_caption(dr, x, y, num, text, u, extra=None):
    f = font('semibold', 15 * u)
    pad = (int(9 * u), int(4 * u))
    r = pill(dr, (x, y), '%s  %s' % (num, text) if num else text, f, (8, 10, 14, 185), TEXT + (255,), pad, radius=6 * u)
    return r


def draw_legend(dr, ctx, x, y, w, u, vertical=True, alpha=0):
    f = font('regular', 14 * u)
    fs = font('semibold', 12 * u)
    rows = ctx['legend']
    lh = 22 * u
    for c in rows:
        col = ctx['class_colours'].get(c, (255, 255, 255))
        dr.rounded_rectangle([x, y + 4 * u, x + 14 * u, y + 18 * u], radius=3 * u, fill=col + (255,))
        dr.text((x + 22 * u, y + 11 * u), c.replace('_', ' '), font=f, fill=TEXT + (255,), anchor='lm')
        n = ctx['legend_counts'].get(c, 0)
        if n:
            dr.text((x + w, y + 11 * u), str(n), font=fs, fill=TEXT_DIM + (255,), anchor='rm')
        y += lh
    return y


def track_rows(ctx, f):
    return [('in view', str(len(ctx['vis'].get(f, [])))), ('in clip', str(ctx['total_tracks'])),
            ('trail', '%g s' % ctx['trail_s']), ('arrow', '%g s ahead' % ctx['arrow_s'])]


TRACK_SRC = {'exporter_gt': 'track products (GT)', 'exporter_sensor': 'track products (simulated tracker)',
             'simulator_state': 'simulator state', 'labels': 'label boxes', 'none': 'none'}


def gt_layers(ctx):
    return [n for n, ok in (('RGB', True), ('depth', ctx['has']['depth']), ('semantic', ctx['has']['semantic']),
                            ('instance', ctx['has']['instance']), ('2D/3D boxes', ctx['has']['boxes']), ('flow', ctx['has']['depth']),
                            ('tracks', ctx['total_tracks'] > 0)) if ok]


def wrap_words(dr, items, f, width, sep=' · '):
    rows, line = [], ''
    for n in items:
        t2 = (line + sep + n) if line else n
        if text_size(dr, t2, f)[0] > width and line:
            rows.append(line)
            line = n
        else:
            line = t2
    if line:
        rows.append(line)
    return rows


def draw_products(dr, ctx, x, y, w, u, rows=None):
    """Track product rows: name (left) + short count (right), the format description below in dim text."""
    fn, fc, fd = font('semibold', 14 * u), font('semibold', 13 * u), font('regular', 12 * u)
    for r in (ctx['products'] if rows is None else rows):
        dr.text((x, y), r['name'], font=fn, fill=TEXT + (255,))
        what = r['what']
        if text_size(dr, r['name'], fn)[0] + text_size(dr, r['short'], fc)[0] + 10 * u <= w:
            dr.text((x + w, y + 1 * u), r['short'], font=fc, fill=ACCENT + (255,), anchor='ra')
        else:   # narrow column: the count goes on the description line
            dr.text((x + w, y + 18 * u), r['short'], font=fc, fill=ACCENT + (255,), anchor='ra')
            room = w - text_size(dr, r['short'], fc)[0] - 10 * u
            while len(what) > 3 and text_size(dr, what + '…', fd)[0] > room:
                what = what[:-1].rstrip()
            what = what if what == r['what'] else what + '…'
        dr.text((x, y + 18 * u), what, font=fd, fill=TEXT_DIM + (255,))
        y += 38 * u
    return y


def draw_sidebar(dr, ctx, f, rect, u):
    sx, sy, sw, sh = rect
    dr.rounded_rectangle([sx, sy, sx + sw, sy + sh], radius=8 * u, fill=PANEL_BG + (255,))
    px = sx + 16 * u
    pw = sw - 32 * u
    y = sy + 16 * u
    bottom = sy + sh - 16 * u
    hf = font('bold', 12 * u)
    f14 = font('regular', 14 * u)
    dr.text((px, y), 'CLASSES', font=hf, fill=TEXT_DIM + (255,))
    dr.text((px + pw, y), 'objects', font=font('regular', 11 * u), fill=TEXT_DIM + (255,), anchor='ra')
    y += 24 * u
    y = draw_legend(dr, ctx, px, y, pw, u)
    y += 18 * u
    dr.text((px, y), 'TRACKS', font=hf, fill=TEXT_DIM + (255,))
    y += 24 * u
    for k, v in track_rows(ctx, f):
        dr.text((px, y), k, font=f14, fill=TEXT + (255,))
        dr.text((px + pw, y), v, font=font('semibold', 14 * u), fill=TEXT + (255,), anchor='ra')
        y += 21 * u
    y += 6 * u
    dr.text((px, y), 'source: ' + TRACK_SRC.get(ctx['track_source_kind'], ''), font=font('regular', 12 * u), fill=TEXT_DIM + (255,))
    y += 16 * u
    fr13 = font('regular', 13 * u)
    gt_rows = wrap_words(dr, gt_layers(ctx), fr13, pw)[:3]
    gt_h = (24 + 19 * len(gt_rows) + 8) * u
    # the primary product: track products, then optional sections while they fit above GROUND TRUTH
    if ctx['products']:
        need = (34 + 38 * len(ctx['products'])) * u
        if y + need < bottom - gt_h:
            y += 18 * u
            dr.text((px, y), 'TRACK PRODUCTS', font=hf, fill=TEXT_DIM + (255,))
            y += 24 * u
            y = draw_products(dr, ctx, px, y, pw, u)
    if 'depth' in ctx.get('grid_panels', VARIANTS) and y + 96 * u < bottom - gt_h:
        y += 16 * u
        dr.text((px, y), 'DEPTH', font=hf, fill=TEXT_DIM + (255,))
        y += 24 * u
        dr.text((px, y), 'range %s – %s' % (fmt_m(ctx['dmin']), fmt_m(ctx['dmax'])), font=f14, fill=TEXT + (255,))
        y += 21 * u
        dr.text((px, y), ('log' if ctx['dlog'] else 'linear') + ' scale, sky dark', font=font('regular', 12 * u), fill=TEXT_DIM + (255,))
        y += 16 * u
    if ctx['camera_rows'] and y + (58 + 21 * len(ctx['camera_rows'])) * u < bottom - gt_h:
        y += 18 * u
        dr.text((px, y), 'CAMERA', font=hf, fill=TEXT_DIM + (255,))
        y += 24 * u
        for k, v in ctx['camera_rows']:
            dr.text((px, y), k, font=f14, fill=TEXT + (255,))
            dr.text((px + pw, y), v, font=font('semibold', 13 * u), fill=TEXT + (255,), anchor='ra')
            y += 21 * u
    if y + gt_h < bottom + 1:
        yb = bottom - len(gt_rows) * 19 * u
        dr.text((px, yb - 24 * u), 'GROUND TRUTH', font=hf, fill=TEXT_DIM + (255,))
        for i, r in enumerate(gt_rows):
            dr.text((px, yb + i * 19 * u), r, font=fr13, fill=TEXT + (255,))


def draw_strip(dr, ctx, f, rect, u):
    """Info strip under side-by-side panels: columns CLASSES | TRACKS | TRACK PRODUCTS (two sub-columns) | GROUND TRUTH."""
    sx, sy, sw, sh = rect
    dr.rounded_rectangle([sx, sy, sx + sw, sy + sh], radius=8 * u, fill=PANEL_BG + (255,))
    hf = font('bold', 12 * u)
    f14 = font('regular', 14 * u)
    pad = 18 * u
    y0 = sy + 16 * u
    yb = y0 + 24 * u
    n_leg = len(ctx['legend'])
    leg_cols = 1 if n_leg <= 6 else 2
    # column widths (fractions of the strip): classes, tracks, products, ground truth
    fr = [0.17 * leg_cols, 0.15, 0.46 if ctx['products'] else 0., 0.16]
    tot = sum(fr)
    widths = [sw * v / tot for v in fr]
    x = sx + pad
    # CLASSES
    cw = widths[0] - 2 * pad
    dr.text((x, y0), 'CLASSES', font=hf, fill=TEXT_DIM + (255,))
    per = n_leg if leg_cols == 1 else math.ceil(n_leg / 2)
    sub_w = (cw - (pad if leg_cols == 2 else 0)) / leg_cols
    legend = ctx['legend']
    for j in range(leg_cols):
        sub = dict(ctx, legend=legend[j * per:(j + 1) * per])
        draw_legend(dr, sub, x + j * (sub_w + pad), yb, sub_w, u)
    x += widths[0]
    # TRACKS
    cw = widths[1] - 2 * pad
    dr.text((x, y0), 'TRACKS', font=hf, fill=TEXT_DIM + (255,))
    y = yb
    for k, v in track_rows(ctx, f):
        dr.text((x, y), k, font=f14, fill=TEXT + (255,))
        dr.text((x + cw, y), v, font=font('semibold', 14 * u), fill=TEXT + (255,), anchor='ra')
        y += 21 * u
    dr.text((x, y + 4 * u), TRACK_SRC.get(ctx['track_source_kind'], ''), font=font('regular', 12 * u), fill=TEXT_DIM + (255,))
    x += widths[1]
    # TRACK PRODUCTS
    if ctx['products']:
        cw = widths[2] - 2 * pad
        dr.line([(x - pad, sy + 14 * u), (x - pad, sy + sh - 14 * u)], fill=(255, 255, 255, 30), width=max(1, int(u)))
        dr.text((x, y0), 'TRACK PRODUCTS', font=hf, fill=TEXT_DIM + (255,))
        half = math.ceil(len(ctx['products']) / 2)
        sub_w = (cw - pad) / 2
        draw_products(dr, ctx, x, yb, sub_w, u, ctx['products'][:half])
        draw_products(dr, ctx, x + sub_w + pad, yb, sub_w, u, ctx['products'][half:])
        x += widths[2]
    # GROUND TRUTH + camera
    cw = sx + sw - pad - x
    dr.text((x, y0), 'GROUND TRUTH', font=hf, fill=TEXT_DIM + (255,))
    fr13 = font('regular', 13 * u)
    y = yb
    for r in wrap_words(dr, gt_layers(ctx), fr13, cw)[:4]:
        dr.text((x, y), r, font=fr13, fill=TEXT + (255,))
        y += 19 * u
    for k, v in ctx['camera_rows'][:2]:
        if y + 21 * u > sy + sh - 10 * u:
            break
        dr.text((x, y + 4 * u), k, font=font('regular', 13 * u), fill=TEXT_DIM + (255,))
        dr.text((x + cw, y + 4 * u), v, font=font('semibold', 13 * u), fill=TEXT + (255,), anchor='ra')
        y += 20 * u


def end_card(ctx, bg_frame, size, u):
    """Closing card of the main video: the track products generated for this clip (the primary output)."""
    W, H = size
    bg = Image.fromarray(np.asarray(bg_frame)).convert('RGB')
    try:
        from PIL import ImageFilter
        bg = bg.filter(ImageFilter.GaussianBlur(6 * u))
    except Exception:  # noqa: BLE001
        pass
    im = Image.blend(Image.new('RGB', (W, H), BG), bg, 0.28).convert('RGBA')
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, 'RGBA')
    rows = ctx['products']
    ft, fs = font('bold', 34 * u), font('regular', 17 * u)
    fh, fn, fw, fc, ff = font('bold', 13 * u), font('semibold', 19 * u), font('regular', 15 * u), font('semibold', 16 * u), font('mono', 13 * u)
    cols = [('PRODUCT', 0.0), ('FORMAT', 0.22), ('CONTENT (THIS CLIP)', 0.47), ('SIZE', 1.0)]
    cw = min(W - 120 * u, 1680 * u)
    row_h = 66 * u
    ch = (150 + 40 + 20) * u + row_h * max(1, len(rows)) + 70 * u
    x0, y0 = (W - cw) / 2, max(40 * u, (H - ch) / 2)
    dr.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=14 * u, fill=(18, 21, 27, 238), outline=(255, 255, 255, 28), width=max(1, int(u)))
    dr.rectangle([x0, y0, x0 + cw, y0 + 4 * u], fill=ACCENT + (255,))
    px = x0 + 40 * u
    pw = cw - 80 * u
    dr.text((px, y0 + 52 * u), 'Track products generated for this clip', font=ft, fill=TEXT + (255,), anchor='lm')
    sub = '%s  ·  %d tracks shown  ·  clip %s' % (ctx['title'], ctx['total_tracks'], ctx['clip'])
    while text_size(dr, sub, fs)[0] > pw and len(sub) > 20:
        sub = sub[:-4] + '…'
    dr.text((px, y0 + 96 * u), sub, font=fs, fill=TEXT_DIM + (255,), anchor='lm')
    y = y0 + 150 * u
    for name, fx in cols:
        dr.text((px + fx * pw, y), name, font=fh, fill=TEXT_DIM + (255,), anchor='ls' if fx < 0.8 else 'rs')
    y += 14 * u
    dr.line([(px, y), (px + pw, y)], fill=(255, 255, 255, 45), width=max(1, int(u)))
    y += 12 * u
    if not rows:
        dr.text((px, y + 24 * u), 'no track products found for this run (tools/track_export_v1.py)', font=fw, fill=TEXT_DIM + (255,))
    for r in rows:
        dr.text((px, y + 22 * u), r['name'], font=fn, fill=TEXT + (255,), anchor='lm')
        files = ', '.join(Path(p).name for p in r['files'])
        while text_size(dr, files, ff)[0] > pw * 0.44 and len(files) > 12:
            files = files[:-4] + '…'
        dr.text((px, y + 46 * u), files, font=ff, fill=TEXT_DIM + (255,), anchor='lm')
        dr.text((px + 0.22 * pw, y + 22 * u), r['what'], font=fw, fill=TEXT + (255,), anchor='lm')
        dr.text((px + 0.47 * pw, y + 22 * u), r['count'], font=fc, fill=ACCENT + (255,), anchor='lm')
        dr.text((px + pw, y + 22 * u), fmt_bytes(r['bytes']), font=fw, fill=TEXT + (255,), anchor='rm')
        y += row_h
        dr.line([(px, y - 6 * u), (px + pw, y - 6 * u)], fill=(255, 255, 255, 18), width=max(1, int(u)))
    note = ('UTC time base, WGS84 + EGM2008 heights; ground truth from the simulator state' +
            ('; simulated-tracker variants alongside' if any(r.get('simulated_tracker') for r in rows) else '') +
            '. Synthetic data — not real world.')
    dr.text((px, y + 26 * u), note, font=font('regular', 14 * u), fill=TEXT_DIM + (255,), anchor='lm')
    im.alpha_composite(ov)
    return im.convert('RGB')


def compose_grid(ctx, f, panels, L):
    W, H = ctx['size']
    u = L['u']
    im = Image.new('RGB', (W, H), BG)
    for (kind, (x, y, w, h)) in zip(ctx['grid_panels'], L['rects']):
        im.paste(panels[kind], (x, y))
    im = im.convert('RGBA')
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, 'RGBA')
    # title bar
    dr.rectangle([0, 0, W, L['title_h']], fill=(18, 21, 27, 255))
    dr.rectangle([0, L['title_h'] - max(1, int(2 * u)), W, L['title_h']], fill=ACCENT + (255,))
    dr.text((L['g'] + 4 * u, 21 * u), ctx['title'], font=font('bold', 26 * u), fill=TEXT + (255,), anchor='lm')
    dr.text((L['g'] + 4 * u, 47 * u), ctx['subtitle'], font=font('regular', 15 * u), fill=TEXT_DIM + (255,), anchor='lm')
    a, b = timecode(ctx, f)
    fm = font('mono', 17 * u)
    dr.text((W - L['g'] - 4 * u, 21 * u if b else 32 * u), a, font=fm, fill=TEXT + (255,), anchor='rm')
    if b:
        dr.text((W - L['g'] - 4 * u, 46 * u), b, font=font('mono', 15 * u), fill=TEXT_DIM + (255,), anchor='rm')
    # panel captions + per-panel readouts
    for i, (kind, (x, y, w, h)) in enumerate(zip(ctx['grid_panels'], L['rects'])):
        draw_caption(dr, x + 10 * u, y + 10 * u, str(i + 1), caption(ctx, kind), u)
        if kind == 'tracks':
            n = len(ctx['vis'].get(f, []))
            txt = '%d in view \u00b7 %d tracks in clip' % (n, ctx['total_tracks'])
            tw = text_size(dr, txt, font('semibold', 13 * u))[0]
            pill(dr, (x + w - tw - 28 * u, y + 11 * u), txt, font('semibold', 13 * u), (8, 10, 14, 185), TEXT + (255,),
                 (int(9 * u), int(4 * u)), radius=6 * u)
        if kind == 'boxes':
            n = len(ctx['dets'].get(f, []))
            txt = '%d object%s' % (n, '' if n == 1 else 's')
            tw = text_size(dr, txt, font('semibold', 13 * u))[0]
            pill(dr, (x + w - tw - 28 * u, y + 11 * u), txt, font('semibold', 13 * u), (8, 10, 14, 185), TEXT + (255,),
                 (int(9 * u), int(4 * u)), radius=6 * u)
        if kind == 'raw' and ctx['raw_kind'] in ('sensor', 'alternative'):
            txt = ctx['sensor_txt'] if ctx['raw_kind'] == 'sensor' else \
                RAW_DIR_NOTES.get(Path(ctx['raw_map'][f]).parent.name, Path(ctx['raw_map'][f]).parent.name)
            fs = font('regular', 12 * u)
            tw = text_size(dr, txt, fs)[0]
            pill(dr, (x + 10 * u, y + h - 32 * u), txt, fs, (8, 10, 14, 170), TEXT_DIM + (255,), (int(8 * u), int(4 * u)), radius=6 * u)
    # sidebar (grid / stack) or info strip (row)
    if L['side']:
        draw_sidebar(dr, ctx, f, L['side'], u)
    if L['strip']:
        draw_strip(dr, ctx, f, L['strip'], u)
    # footer
    fy = H - L['footer_h'] / 2
    if ctx['footer']:
        dr.text((L['g'] + 4 * u, fy), ctx['footer'], font=font('semibold', 15 * u), fill=TEXT + (255,), anchor='lm')
    dr.text((W - L['g'] - 4 * u, fy), 'clip %s' % ctx['clip'], font=font('mono', 13 * u), fill=TEXT_DIM + (255,), anchor='rm')
    im.alpha_composite(ov)
    return im.convert('RGB')


def compose_single(ctx, f, kind, panel, u):
    W, H = ctx['single_size']
    im = panel.convert('RGBA')
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, 'RGBA')
    m = 18 * u
    # title block top-left
    ft = font('bold', 24 * u)
    fsub = font('regular', 14 * u)
    tw = max(text_size(dr, ctx['title'], ft)[0], text_size(dr, caption(ctx, kind) + '  \u00b7  ' + ctx['subtitle'], fsub)[0])
    dr.rounded_rectangle([m, m, m + tw + 32 * u, m + 70 * u], radius=10 * u, fill=(8, 10, 14, 175))
    dr.text((m + 16 * u, m + 22 * u), ctx['title'], font=ft, fill=TEXT + (255,), anchor='lm')
    dr.text((m + 16 * u, m + 50 * u), caption(ctx, kind) + '  \u00b7  ' + ctx['subtitle'], font=fsub, fill=TEXT_DIM + (255,), anchor='lm')
    a, b = timecode(ctx, f)
    fm = font('mono', 16 * u)
    lines = [a] + ([b] if b else [])
    tw = max(text_size(dr, s, fm)[0] for s in lines)
    hh = (22 * len(lines) + 16) * u
    dr.rounded_rectangle([W - m - tw - 32 * u, m, W - m, m + hh], radius=10 * u, fill=(8, 10, 14, 175))
    for i, s in enumerate(lines):
        dr.text((W - m - 16 * u, m + (19 + 22 * i) * u), s, font=fm, fill=(TEXT if i == 0 else TEXT_DIM) + (255,), anchor='rm')
    if kind in ('tracks', 'boxes') and ctx['legend']:
        lw = 200 * u
        n = len(ctx['legend'])
        extra = 26 * u if kind == 'tracks' else 0
        hh = (n * 22 + 20) * u + extra
        x0, y0 = m, H - m - hh - (34 * u if ctx['footer'] else 0)
        dr.rounded_rectangle([x0, y0, x0 + lw + 32 * u, y0 + hh], radius=10 * u, fill=(8, 10, 14, 175))
        y = draw_legend(dr, ctx, x0 + 16 * u, y0 + 10 * u, lw, u)
        if kind == 'tracks':
            dr.text((x0 + 16 * u, y + 4 * u), '%d tracks in view \u00b7 %d in clip' % (len(ctx['vis'].get(f, [])), ctx['total_tracks']),
                    font=font('semibold', 13 * u), fill=TEXT + (255,))
    if ctx['footer']:
        ff = font('semibold', 14 * u)
        tw = text_size(dr, ctx['footer'], ff)[0]
        dr.rounded_rectangle([m, H - m - 28 * u, m + tw + 24 * u, H - m], radius=8 * u, fill=(8, 10, 14, 175))
        dr.text((m + 12 * u, H - m - 14 * u), ctx['footer'], font=ff, fill=TEXT + (255,), anchor='lm')
    im.alpha_composite(ov)
    return im.convert('RGB')


def render_frame(f):
    ctx = CTX
    W, H = ctx['single_size']
    out = {}
    cache = {}
    if ctx['grid']:
        cache['grid_mode'] = True
        L = layout(ctx)
        panels = {k: render_panel(ctx, k, f, r[2], r[3], L['u'], cache) for k, r in zip(ctx['grid_panels'], L['rects'])}
        out['grid'] = np.asarray(compose_grid(ctx, f, panels, L)).tobytes()
    for k in ctx['singles']:
        cache['grid_mode'] = False
        u = H / 1080.
        p = render_panel(ctx, k, f, W, H, u * 1.25, cache)  # full-frame panel: larger tags / lines
        out[k] = np.asarray(compose_single(ctx, f, k, p, u)).tobytes()
    return f, out


# ------------------------------------------------------------------------------------------------ main
def parse_size(s):
    m = re.match(r'^(\d+)[xX](\d+)$', s)
    if not m:
        raise argparse.ArgumentTypeError('size must be WxH')
    w, h = int(m.group(1)), int(m.group(2))
    return w // 2 * 2, h // 2 * 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dir')
    p.add_argument('--out', required=True, help='grid MP4 path; single variants are written as <stem>_<variant>.mp4')
    p.add_argument('--title')
    p.add_argument('--footer', default='TruthTracks v1.0 \u2014 synthetic, fully labelled')
    p.add_argument('--pov', default='auto', choices=['auto', 'ground', 'drone', 'aerial', 'satellite'])
    p.add_argument('--size', type=parse_size, help='output WxH (default: 4 panels 1920x1080; 2 panels %d wide, height from '
                   'the layout; single-panel variants: the source resolution)' % AUTO_2P_WIDTH)
    p.add_argument('--layout', default='auto', choices=['auto', 'grid', 'row', 'stack'],
                   help="auto: 4 panels -> 2x2 grid + sidebar; 2 panels -> 'stack' (one above the other + compact sidebar) "
                   "for sources at least %.1f:1 wide (SkySat 2560x1080), else 'row' (side by side + info strip)" % STACK_ASPECT)
    p.add_argument('--end-card', type=float, default=4.0, help='seconds of the closing track-products card on the main video (0 = off)')
    p.add_argument('--single', default='', help='comma list of raw,tracks,depth,boxes single-panel variants')
    p.add_argument('--all-variants', action='store_true')
    p.add_argument('--no-grid', action='store_true', help='only the single-panel variants')
    p.add_argument('--trail-s', type=float, default=3.0)
    p.add_argument('--arrow-s', type=float, default=1.0, help='velocity arrow = seconds of travel (clamped on screen)')
    p.add_argument('--boxes3d', action='store_true')
    p.add_argument('--classes', help='comma list of classes for boxes / tracks (default: dynamic objects + animals)')
    p.add_argument('--min-box-px', type=float, default=4.0, help='min box side (render px) to draw')
    p.add_argument('--label-mode', default='auto', choices=['auto', 'full', 'id', 'none'])
    p.add_argument('--max-tags', type=int, default=24, help='max text tags per panel (declutter)')
    p.add_argument('--sensor', default='auto', choices=['auto', 'on', 'off'])
    p.add_argument('--rgb-dir', help='alternative raw image dir (e.g. run/images/pan)')
    p.add_argument('--tracks-dir', help='track_export_v1 product dir (default <run>/tracks_v1)')
    p.add_argument('--track-product', default='gt', choices=['gt', 'sensor'])
    p.add_argument('--fps', type=float)
    p.add_argument('--hold', type=int, default=1, help='repeat every frame N times')
    p.add_argument('--still', type=int, nargs='?', const=-1, default=None, help='also save a PNG of this frame (default middle)')
    p.add_argument('--start', type=int)
    p.add_argument('--end', type=int)
    p.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 2))
    p.add_argument('--crf', type=int, default=16)
    p.add_argument('--panels', default='auto', help="grid panels: 'auto' (drone / aerial / satellite POV: raw,tracks only; "
                   "ground: all four), 'all', or a comma list of 2 or 4 of raw,tracks,depth,boxes")
    a = p.parse_args()
    singles = VARIANTS[:] if a.all_variants else [s.strip() for s in a.single.split(',') if s.strip()]
    bad = set(singles) - set(VARIANTS)
    if bad:
        p.error('unknown variants: %s' % ', '.join(sorted(bad)))
    a.singles = singles
    if a.no_grid and not singles:
        p.error('--no-grid needs --single or --all-variants')
    t0 = time.time()
    ctx, info = build_context(a)
    if a.panels == 'auto':
        ctx['grid_panels'] = ['raw', 'tracks'] if ctx['pov'] in ('drone', 'aerial', 'satellite') else VARIANTS[:]
    elif a.panels == 'all':
        ctx['grid_panels'] = VARIANTS[:]
    else:
        ctx['grid_panels'] = [x.strip() for x in a.panels.split(',') if x.strip()]
        if len(ctx['grid_panels']) not in (2, 4) or set(ctx['grid_panels']) - set(VARIANTS):
            p.error('--panels needs 2 or 4 of raw,tracks,depth,boxes')
    info['grid_panels'] = ctx['grid_panels']
    ctx['layout_req'] = a.layout
    ctx['size'] = choose_layout(ctx, a.size)
    Ws, Hs = ctx['src_size']
    if a.size:
        ctx['single_size'] = a.size
    else:
        k = min(1., 3840. / Ws)
        ctx['single_size'] = (int(Ws * k) // 2 * 2, int(Hs * k) // 2 * 2)
    info['layout'] = ctx['layout']
    for w in info['warnings']:
        print('warning:', w)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stem = out.with_suffix('')
    targets = ([('grid', out)] if ctx['grid'] else []) + [(k, Path(str(stem) + '_' + k + '.mp4')) for k in singles]
    ffmpeg, ff_src = find_ffmpeg()
    fps = a.fps or ctx['fps_run']
    sizes = {k: (ctx['size'] if k == 'grid' else ctx['single_size']) for k, _ in targets}
    W, H = ctx['size']
    enc = ['-c:v', 'libx264', '-preset', 'slow', '-crf', str(a.crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart']
    procs = {}
    for k, path in targets:
        cmd = [ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % sizes[k], '-r', '%g' % fps,
               '-i', '-', '-an'] + enc + [str(path)]
        procs[k] = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    still_f = None
    if a.still is not None:
        still_f = ctx['flist'][len(ctx['flist']) // 2] if a.still < 0 or a.still not in ctx['flist'] else a.still
    t_setup = time.time() - t0
    t1 = time.time()
    n = 0
    workers = max(1, a.workers)
    print('composing %d frames (%s, %d workers, track source: %s)' % (len(ctx['flist']), ', '.join(k for k, _ in targets), workers,
                                                                     ctx['track_source']))
    if workers > 1:
        pool = mp.get_context('spawn').Pool(workers, initializer=_init, initargs=(ctx,))
        it = pool.imap(render_frame, ctx['flist'], chunksize=1)
    else:
        _init(ctx)
        pool = None
        it = map(render_frame, ctx['flist'])
    last_grid = None
    end_frames = 0
    try:
        for f, frames in it:
            for k, path in targets:
                buf = frames[k]
                for _ in range(max(1, a.hold)):
                    procs[k].stdin.write(buf)
                if f == still_f:
                    Image.frombytes('RGB', sizes[k], buf).save(path.with_suffix('.png'))
            if 'grid' in frames:
                last_grid = frames['grid']
            n += 1
            if n % 25 == 0:
                print('  %d / %d frames (%.2f s/frame)' % (n, len(ctx['flist']), (time.time() - t1) / n))
        if a.end_card > 0 and last_grid is not None:   # closing card: the track products of the clip
            card = end_card(ctx, Image.frombytes('RGB', ctx['size'], last_grid), ctx['size'], ui_unit(ctx, *ctx['size']))
            card.save(Path(str(stem) + '_products.png'))
            buf = card.tobytes()
            end_frames = int(round(a.end_card * fps))
            for _ in range(end_frames):
                procs['grid'].stdin.write(buf)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        for k in procs:
            procs[k].stdin.close()
            procs[k].wait()
    t_comp = time.time() - t1
    rc = {k: procs[k].returncode for k in procs}
    tracks = ctx['tracks']
    by_cls = {}
    for tr in tracks.values():
        by_cls[tr['cls']] = by_cls.get(tr['cls'], 0) + 1
    side = dict(format=FORMAT, created_utc=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                run=info['run'], clip=ctx['clip'], rig=ctx['meta_rig'], pov=ctx['pov'], title=ctx['title'], footer=ctx['footer'],
                outputs={k: str(pth) for k, pth in targets}, stills=({k: str(pth.with_suffix('.png')) for k, pth in targets} if still_f is not None else {}),
                still_frame=still_f, size=[W, H], single_size=list(ctx['single_size']), layout=ctx['layout'], grid_panels=ctx['grid_panels'],
                end_card=dict(seconds=a.end_card, frames=end_frames, still=str(Path(str(stem) + '_products.png')) if end_frames else None,
                              products=ctx['products']), frames=len(ctx['flist']), frame_range=[ctx['flist'][0], ctx['flist'][-1]],
                fps=fps, run_fps=round(ctx['fps_run'], 4), hold=a.hold, duration_s=round((len(ctx['flist']) * max(1, a.hold) + end_frames) / fps, 3),
                inputs=dict(raw=info['raw_dir'], raw_kind=ctx['raw_kind'], render_size=list(ctx['render_size']), raw_size=list(ctx['src_size']),
                            labels_boxes=str(Path(info['run']) / 'labels/boxes'), cameras=str(Path(info['run']) / 'labels/frames.json'),
                            depth=ctx['depth_dir'], tracks_dir=info['tracks_dir'], sensor=ctx['sensor_txt'],
                            environment_utc=info['manifest_utc'] or None),
                classes_filter=info['classes'], track_source=ctx['track_source'], track_source_kind=ctx['track_source_kind'],
                track_product=a.track_product,
                tracks_shown=dict(total=len(tracks), by_class=by_cls),
                detections=dict(boxes_by_class=info['det_counts'], objects_by_class=info['det_tracks']),
                depth_range_m=[round(ctx['dmin'], 3), round(ctx['dmax'], 3)], trail_s=a.trail_s, arrow_s=a.arrow_s, boxes3d=a.boxes3d,
                min_box_px=a.min_box_px, warnings=info['warnings'],
                ffmpeg=dict(exe=ffmpeg, source=ff_src, input=['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', '%g' % fps],
                            output=enc, returncodes=rc),
                timing=dict(setup_s=round(t_setup, 2), compose_s=round(t_comp, 2), s_per_frame=round(t_comp / max(1, n), 3), workers=workers))
    if info['track_index']:
        side['track_products'] = {k: info['track_index'].get(k) for k in ('format', 'pov', 'counts', 'classes_exported')}
    out.with_suffix('.json').write_text(json.dumps(side, indent=1, default=str) + '\n', encoding='utf-8')
    print(json.dumps({k: side[k] for k in ('outputs', 'frames', 'fps', 'track_source', 'tracks_shown', 'timing')}, indent=1, default=str))
    if any(rc.values()):
        sys.exit('ffmpeg failed: %s' % rc)


if __name__ == '__main__':
    main()
