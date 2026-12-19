"""MIT. Distance-consistency check for vegetated ground (same ground patch seen at eye level, 70 m oblique,
120 m nadir and 1.5 km nadir, all at one fixed exposure).

  ff_consistency.py views <out.json> <scene> [...]            choose a vegetated target per scene + 4 cameras
  ff_consistency.py render <views.json> <label> [--scene-suffix _classes_v3] [--scene-directory DIR] [--only a,b]
  ff_consistency.py measure <views.json> <label> [<label2> ...]   metrics + comparison sheet

Every render goes through tools/ue_lock.py (one Unreal job at a time). Metrics are computed on the ground disc of
radius R around the target, by intersecting each pixel ray with the local terrain plane:
mean linear RGB / luma / chroma, and cell contrast = coefficient of variation of the per-2 m-cell mean luma
(resolution independent, so it compares eye-level and 1.5 km views of the same ground).
"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from benchmark_views import solar_utc, terrain_heights  # noqa: E402

PY = ROOT / '.venv/Scripts/python.exe'
VIEWS = ('eye', 'oblique70', 'nadir120', 'nadir1500')
FOCAL = {'eye': 24., 'oblique70': 35., 'nadir120': 24., 'nadir1500': 24.}
R_DISC = 10.
CELL = 2.
W, H = 1280, 720
EXPOSURE = .005


def load(scene):
    return json.loads((ROOT / 'data/scenes' / f'{scene}.json').read_text(encoding='utf-8'))


def vegetated_weight(key):
    def raster(spec):
        return np.asarray(Image.open(ROOT / spec['file']).convert('RGBA'), dtype=np.float32) / 255
    w0 = raster(key['weights'][0]); w3 = raster(key['weights'][3])
    return np.clip(w0[..., 0] + w0[..., 1] + w3[..., 2], 0, 1)


def choose(scene_name):
    scene = load(scene_name + '_classes_v3'); key = scene['ground_materials']['surface_classes_v3']; ext = key['extent_m']
    veg = vegetated_weight(key); h, w = veg.shape
    trees = np.asarray([t['position'][:2] for t in (scene.get('vegetation') or {}).get('instances') or []] or [[1e9, 1e9]], dtype=np.float64)
    blds = [np.asarray([p[:2] for p in b.get('footprint') or []]) for b in scene.get('buildings') or []]
    blds = np.concatenate([b for b in blds if len(b)] or [np.zeros((0, 2))]) if blds else np.zeros((0, 2))

    def vw(e, n):
        c = np.clip(((np.asarray(e) - ext['west_m']) / (ext['east_m'] - ext['west_m']) * w).astype(int), 0, w - 1)
        r = np.clip(((ext['north_m'] - np.asarray(n)) / (ext['north_m'] - ext['south_m']) * h).astype(int), 0, h - 1)
        return veg[r, c]
    ring = [(R_DISC * 1.4 * math.cos(a) * s, R_DISC * 1.4 * math.sin(a) * s) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False) for s in (.3, .65, 1.)]
    best = None
    for e in np.arange(-120, 121, 6.):
        for n in np.arange(-120, 121, 6.):
            score = float(np.mean([vw(e + dx, n + dy) for dx, dy in ring]))
            if score < .8:
                continue
            if np.min(np.hypot(trees[:, 0] - e, trees[:, 1] - n)) < R_DISC + 12 or (len(blds) and np.min(np.hypot(blds[:, 0] - e, blds[:, 1] - n)) < R_DISC + 25):
                continue
            score -= 2e-4 * math.hypot(e, n)
            if best is None or score > best[0]:
                best = (score, e, n)
    if best is None:
        raise RuntimeError('no vegetated target in ' + scene_name)
    _, te, tn = best
    terrain = scene['terrain']
    # Camera azimuth: the direction (from the target) whose 120 m ray is most vegetated and tree-free.
    bestd = None
    for a in np.radians(np.arange(0, 360, 30)):
        d = (math.cos(a), math.sin(a)); s = np.linspace(4, 110, 30)
        e, n = te + d[0] * s, tn + d[1] * s
        sc = float(np.mean(vw(e, n))) - .02 * float(np.sum(np.min(np.hypot(trees[:, 0][:, None] - e[None], trees[:, 1][:, None] - n[None]), axis=0) < 5))
        if bestd is None or sc > bestd[0]:
            bestd = (sc, d)
    d = bestd[1]; tz = float(terrain_heights(terrain, te, tn)); target = [te, tn, tz]
    views = {}
    for name, back, up in (('eye', 14., 1.7), ('oblique70', 100., 70.)):
        ce, cn = te + d[0] * back, tn + d[1] * back
        views[name] = dict(camera=[ce, cn, float(terrain_heights(terrain, ce, cn)) + up], look_at=target)
    for name, hgt in (('nadir120', 120.), ('nadir1500', 1500.)):
        views[name] = dict(camera=[te, tn, tz + hgt], look_at=[te, tn + .01 * hgt, tz])
    for v in views.values():
        v['focus_m'] = math.dist(v['camera'], v['look_at'])
    # local terrain plane (gradient over +-6 m)
    gx = (float(terrain_heights(terrain, te + 6, tn)) - float(terrain_heights(terrain, te - 6, tn))) / 12
    gy = (float(terrain_heights(terrain, te, tn + 6)) - float(terrain_heights(terrain, te, tn - 6))) / 12
    return dict(scene=scene_name, target=target, plane_gradient=[gx, gy], utc=solar_utc(scene['origin']['longitude']), views=views)


def render(case, view, label, suffix, scene_dir):
    v = case['views'][view]
    report = ROOT / 'reports/benchmark' / f'{label}_{case["scene"]}_{view}.json'
    import os
    lock = [] if os.environ.get('FF_IN_LOCK') else [str(PY), str(ROOT / 'tools/ue_lock.py'), '--label', 'ff', '--']  # already inside one ue_lock session
    cmd = lock + [str(PY), str(ROOT / 'tools/run_dataset_export.py'),
           '--scene', case['scene'] + suffix, '--runtime', '--expect-terrain-mode', 'runtime',
           '--duration', '.125', '--fps', '24', '--samples', '8', '--width', str(W), '--height', str(H), '--count', '0',
           '--exposure', str(EXPOSURE), '--iso', '50', '--aperture', '8', '--utc', case['utc'], '--static-water',
           '--cloud-preset', 'cirrus', '--cloud-quality', 'balanced', '--focal-length', str(FOCAL[view]),
           '--focus-distance', str(v['focus_m']), '--camera-position', *map(str, v['camera']), '--camera-look-at', *map(str, v['look_at']),
           '--stable-render-sampling', '--tree-root-audit', '--timeout', '1500', '--report', str(report)]
    if scene_dir:
        cmd[cmd.index('--runtime'):cmd.index('--runtime')] = ['--scene-directory', str(scene_dir)]
    for attempt in range(3):
        if report.exists():
            report.unlink()
        code = subprocess.run(cmd, cwd=ROOT).returncode
        try:
            data = json.loads(report.read_text())
            if data.get('runs'):  # integrity warnings (passed=False) still give a usable frame; retry only on no output
                return dict(view=view, run=data['runs'][0], exit_code=code)
        except Exception:
            pass
    return dict(view=view, run=None, exit_code=code)


def frame_path(label, scene, view):
    p = ROOT / 'reports/benchmark' / f'{label}_{scene}_{view}.json'
    try:
        run = json.loads(p.read_text())['runs'][0]
    except Exception:
        return None
    f = Path(run) / 'images/rgb/000000.png'
    return f if f.exists() else None


def ground_map(case, view, w=W, h=H):
    """Per-pixel ground (east, north) on the local terrain plane, and validity (inside the disc, in front)."""
    v = case['views'][view]; c = np.array(v['camera']); t = np.array(v['look_at'])
    f = t - c; f /= np.linalg.norm(f); up = np.array([0, 0, 1.])
    r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f)
    fpx = FOCAL[view] / 36. * w
    xs, ys = np.meshgrid(np.arange(w) + .5 - w / 2, np.arange(h) + .5 - h / 2)
    d = f[None, None] + xs[..., None] / fpx * r[None, None] - ys[..., None] / fpx * u[None, None]
    T = np.array(case['target']); gx, gy = case['plane_gradient']
    n = np.array([-gx, -gy, 1.]); n /= np.linalg.norm(n)
    denom = d @ n; s = ((T - c) @ n) / np.where(np.abs(denom) < 1e-9, 1e-9, denom)
    p = c[None, None] + s[..., None] * d
    rel = p[..., :2] - T[None, None, :2]
    ok = (s > 0) & (np.hypot(rel[..., 0], rel[..., 1]) < R_DISC)
    return rel, ok


def metrics(img, rel, ok):
    a = np.asarray(img, dtype=np.float64) / 255
    lin = a ** 2.2
    luma = lin @ np.array([.2126, .7152, .0722])
    sel = lin[ok]
    if len(sel) < 4:
        return None
    mean = sel.mean(0); L = float(luma[ok].mean())
    ci = np.floor(rel[ok] / CELL).astype(int); key = ci[:, 0] * 1000 + ci[:, 1]
    lum = luma[ok]; uk, inv = np.unique(key, return_inverse=True)
    cell = np.bincount(inv, lum) / np.bincount(inv)
    # display-space (gamma) pixel contrast, informational: depends on resolution
    return dict(mean_lin=[round(float(x), 4) for x in mean], luma=round(L, 4), rg=round(float(mean[0] / mean[1]), 3), bg=round(float(mean[2] / mean[1]), 3),
                cell_cv=round(float(cell.std() / max(cell.mean(), 1e-6)), 4), cells=int(len(uk)), pixel_cv=round(float(lum.std() / max(lum.mean(), 1e-6)), 4), pixels=int(ok.sum()))


def crop(img, ok, size=300):
    ys, xs = np.nonzero(ok)
    if len(xs) == 0:
        return Image.new('RGB', (size, size), (90, 0, 0))
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; half = max(x1 - x0, y1 - y0, 8) / 2 * 1.1
    box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
    return img.crop(box).resize((size, size), Image.LANCZOS if half > size / 2 else Image.NEAREST)


def measure(views_file, labels):
    cases = json.loads(Path(views_file).read_text())['cases']
    try:
        font = ImageFont.truetype('arial.ttf', 15)
    except OSError:
        font = ImageFont.load_default()
    out = {}
    tile, full = 300, (384, 216)
    sheet = Image.new('RGB', (len(VIEWS) * (tile + full[0] + 8), len(cases) * len(labels) * (tile + 8)), (25, 25, 25))
    row = 0
    for case in cases:
        for label in labels:
            res = {}
            for col, view in enumerate(VIEWS):
                fp = frame_path(label, case['scene'], view)
                x = col * (tile + full[0] + 8); y = row * (tile + 8)
                if not fp:
                    continue
                img = Image.open(fp).convert('RGB'); rel, ok = ground_map(case, view, *img.size)
                m = metrics(img, rel, ok); res[view] = m
                c = crop(img, ok, tile); dr = ImageDraw.Draw(c)
                if m:
                    text = f'{view} L={m["luma"]:.3f} r/g={m["rg"]:.2f} b/g={m["bg"]:.2f}\ncellCV={m["cell_cv"]:.3f}'
                    dr.rectangle([0, 0, tile, 38], fill=(0, 0, 0)); dr.text((4, 2), text, fill=(255, 255, 255), font=font)
                sheet.paste(c, (x, y))
                f = img.copy(); dd = ImageDraw.Draw(f)
                ys, xs = np.nonzero(ok)
                if len(xs):
                    dd.rectangle([xs.min(), ys.min(), xs.max(), ys.max()], outline=(255, 0, 0), width=4)
                f = f.resize(full, Image.LANCZOS); ImageDraw.Draw(f).text((4, 2), f'{case["scene"]} [{label}]', fill=(255, 255, 0), font=font)
                sheet.paste(f, (x + tile + 4, y))
            ls = [m['luma'] for m in res.values() if m]; cv = [m['cell_cv'] for m in res.values() if m]
            rg = [m['rg'] for m in res.values() if m]; bg = [m['bg'] for m in res.values() if m]
            if ls:
                ref = float(np.median(ls))
                res['summary'] = dict(luma_spread=round((max(ls) - min(ls)) / ref, 3), luma_max_dev=round(max(abs(l / ref - 1) for l in ls), 3),
                                      rg_spread=round(max(rg) - min(rg), 3), bg_spread=round(max(bg) - min(bg), 3),
                                      cell_cv_min=round(min(cv), 3), cell_cv_max=round(max(cv), 3))
            out.setdefault(case['scene'], {})[label] = res
            row += 1
    name = '_vs_'.join(labels)
    path = ROOT / 'reports/screenshots/progress' / f'ff_consistency_{name}.png'; sheet.save(path)
    (ROOT / 'reports/benchmark' / f'ff_consistency_{name}.json').write_text(json.dumps(out, indent=1) + '\n')
    for scene, by in out.items():
        for label, res in by.items():
            print(scene, label, json.dumps(res.get('summary')))
            for v in VIEWS:
                if res.get(v):
                    print('   ', v, json.dumps(res[v]))
    print(path)


def main():
    p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('args', nargs='+')
    p.add_argument('--scene-suffix', default='_classes_v3'); p.add_argument('--scene-directory'); p.add_argument('--only', default='')
    p.add_argument('--views-only', default='')
    a = p.parse_args()
    if a.cmd == 'views':
        out = Path(a.args[0]); out.write_text(json.dumps(dict(version='ff_consistency_v1', cases=[choose(s) for s in a.args[1:]]), indent=1) + '\n'); print(out)
    elif a.cmd == 'render':
        cases = json.loads(Path(a.args[0]).read_text())['cases']; label = a.args[1]
        for case in cases:
            if a.only and case['scene'] not in a.only.split(','):
                continue
            for view in (a.views_only.split(',') if a.views_only else VIEWS):
                print(json.dumps(dict(scene=case['scene'], **render(case, view, label, a.scene_suffix, a.scene_directory))), flush=True)
    elif a.cmd == 'measure':
        measure(a.args[0], a.args[1:])


if __name__ == '__main__':
    main()


def flicker(label, scene, view):
    """Static-camera temporal instability: frames 1 and 2 of the same pose (frame 0 = warm-up). Returns the mean absolute
    luma change relative to the mean, and the fraction of pixels changing by > 4 %, over the whole frame."""
    fp = frame_path(label, scene, view)
    if not fp:
        return None
    frames = sorted(fp.parent.glob('*.png'))
    if len(frames) < 3:
        return None
    a, b = (np.asarray(Image.open(f).convert('RGB'), dtype=np.float64) / 255 for f in frames[1:3])
    la, lb = (x ** 2.2 @ np.array([.2126, .7152, .0722]) for x in (a, b))
    d = np.abs(la - lb); m = max(float(la.mean()), 1e-6)
    return dict(mad_rel=round(float(d.mean()) / m, 5), frac_gt4=round(float((d > .04 * np.maximum(la, .02)).mean()), 5))
