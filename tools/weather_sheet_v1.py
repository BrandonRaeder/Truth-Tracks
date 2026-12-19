"""MIT. Weather v1 validation: a compact contact sheet (<= 10 small frames) and one short rain clip.

    weather_sheet_v1.py sheet <label> [--only name,...]     -> reports/weather/<label>.json, reports/screenshots/progress/weather_<label>.png
    weather_sheet_v1.py clip  <label>                        -> reports/screenshots/progress/weather_<label>.mp4

Run inside ONE tools/ue_lock.py call (each case is one UE job, sequential). Cameras: street views are derived from the
scene's own road network (a carriageway near the scene centre; camera on its verge at eye height looking along it),
other views reuse benchmark view files. Exposure: the conditions EV100 prior (--weather-exposure), then one deterministic
metering pass when the frame median is > 0.8 EV off the class key (night keys are darker), as tools/run_benchmark_grid.py.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
PY = ROOT / '.venv/Scripts/python.exe'
OUT = ROOT / 'reports/screenshots/progress'
CARRIAGEWAY = {'primary', 'secondary', 'tertiary', 'residential', 'unclassified', 'trunk', 'living_street'}


def views(path, scene, name):
    for c in json.loads((ROOT / path).read_text())['cases']:
        if c['scene'] == scene:
            v = c['views'][name]; return v['camera'], v['look_at'], v['focus_m']
    raise KeyError((path, scene, name))


def street_view(scene_name, pick=0, side=1.):
    """Eye-level camera on the verge of a carriageway near the scene centre, looking along it."""
    scene = json.loads((ROOT / 'data/scenes' / f'{scene_name}.json').read_text(encoding='utf-8'))
    t = scene['terrain']; z = np.asarray(t['heights_m']).reshape(t['height'], t['width'])
    def ground(e, n):
        u = (e - t['west_m']) / (t['east_m'] - t['west_m']) * (t['width'] - 1); v = (t['north_m'] - n) / (t['north_m'] - t['south_m']) * (t['height'] - 1)
        return float(z[int(round(min(max(v, 0), t['height'] - 1))), int(round(min(max(u, 0), t['width'] - 1)))])
    cands = []
    for r in scene.get('roads', []):
        if (r.get('tags') or {}).get('highway') not in CARRIAGEWAY:
            continue
        p = np.asarray([q[:2] for q in r['points']], dtype=float)
        for i in range(len(p) - 1):
            a, b = p[i], p[i + 1]; L = np.linalg.norm(b - a)
            if L < 45:
                continue
            mid = (a + b) / 2; cands.append((np.linalg.norm(mid), a, b, float(r.get('width_m') or 7)))
    cands.sort(key=lambda c: c[0]); _, a, b, w = cands[min(pick, len(cands) - 1)]
    d = (b - a) / np.linalg.norm(b - a); nrm = np.array([d[1], -d[0]]) * side
    cam = a + d * 4 + nrm * (w / 2 + 2.2); look = a + d * 40 + nrm * (w * .1)
    return [*map(float, cam), ground(*cam) + 1.7], [*map(float, look), ground(*look) + .6], 30.


CASES = {
    'denver_dry': dict(scene='ecology_denver_classes_v3_lanes_v1', street=0, utc='2026-06-21T17:30:00Z', args=['--weather', 'clear'], key=.42),
    'denver_rain': dict(scene='ecology_denver_classes_v3_lanes_v1', street=0, utc='2026-06-21T17:30:00Z', args=['--weather', 'rain'], key=.40),
    'denver_rain_far': dict(scene='ecology_denver_classes_v3_lanes_v1', view=('reports/benchmark/benchmark_views_v9.json', 'ecology_denver', 'far'),
                            utc='2026-06-21T17:30:00Z', args=['--weather', 'heavy_rain'], key=.40, focal=35),
    'denver_fog_dawn': dict(scene='ecology_denver_classes_v3_lanes_v1', street=0, utc='2026-10-20T12:00:00Z', args=['--weather', 'fog', '--time-of-day', 'dawn'], key=.45),
    'denver_snow_slush': dict(scene='ecology_denver_classes_v3_lanes_v1', street=0, utc='2026-01-20T19:00:00Z', args=['--weather', 'snowfall'], key=.48),
    'alki_dusk': dict(scene='ecology_alki_classes_v3', view=('reports/benchmark/benchmark_views_v9.json', 'ecology_alki', 'far'),
                      utc='2026-09-20T12:00:00Z', args=['--weather', 'after_rain', '--time-of-day', 'dusk'], key=.30, focal=35),
    'siena_night': dict(scene='newloc_siena_classes_v3', view=('reports/benchmark/bld5_views_v1.json', 'newloc_siena', 'near'),
                        utc='2026-03-14T12:00:00Z', args=['--weather', 'clear', '--time-of-day', 'night'], key=.16),
    'yellowknife_snow': dict(scene='newloc_yellowknife_classes_v3', view=('reports/benchmark/benchmark_views_new_v1.json', 'newloc_yellowknife', 'near'),
                             utc='2026-02-10T19:30:00Z', args=['--weather', 'snow'], key=.50),
    'yellowknife_snowfall_far': dict(scene='newloc_yellowknife_classes_v3', view=('reports/benchmark/benchmark_views_new_v1.json', 'newloc_yellowknife', 'far'),
                                     utc='2026-02-10T19:30:00Z', args=['--weather', 'heavy_snow'], key=.50, focal=35),
    'nizwa_dust': dict(scene='newloc_nizwa_classes_v3', view=('reports/benchmark/benchmark_views_new_v1.json', 'newloc_nizwa', 'far'),
                       utc='2026-05-15T07:00:00Z', args=['--weather', 'dust'], key=.42, focal=35),
}


def camera(case):
    if 'view' in case:
        return views(*case['view'])
    return street_view(case['scene'], case.get('street', 0))


def render(name, case, label, exposure=None, duration=.125, fps=24, samples=8, size=(960, 540), extra=()):
    cam, look, focus = camera(case)
    report = ROOT / 'reports/weather' / f'{label}_{name}.json'
    report.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(PY), str(ROOT / 'tools/run_dataset_export.py'), '--scene', case['scene'], '--runtime', '--duration', str(duration), '--fps', str(fps),
           '--samples', str(samples), '--width', str(size[0]), '--height', str(size[1]), '--count', '0', '--utc', case['utc'], '--static-water',
           '--cloud-quality', 'balanced', '--focal-length', str(case.get('focal', 24)), '--focus-distance', str(focus),
           '--camera-position', *map(str, cam), '--camera-look-at', *map(str, look), '--stable-render-sampling', '--timeout', '1500',
           '--report', str(report), *case['args'], *extra]
    if exposure:
        cmd += ['--exposure', str(exposure['exposure_s']), '--iso', str(exposure['iso']), '--aperture', str(exposure['aperture'])]
    else:
        cmd += ['--weather-exposure']
    code = subprocess.run(cmd, cwd=ROOT).returncode
    out = dict(name=name, scene=case['scene'], exit_code=code, report=report.relative_to(ROOT).as_posix(), camera=cam, look_at=look)
    try:
        data = json.loads(report.read_text()); out.update(passed=data.get('passed'), run=data['runs'][0] if data.get('runs') else None)
        wc = data.get('weather_conditions') or {}
        out.update(labels=wc.get('labels'), surface=wc.get('native'), utc=wc.get('utc'), exposure_prior=wc.get('exposure'))
        cmdline = data.get('command', [])
        out['camera_settings'] = {k: next((c.split('=', 1)[1] for c in cmdline if c.startswith(f'-TT{k}=')), None) for k in ('ExposureS', 'ISO', 'Aperture')}
    except Exception as error:
        out.update(passed=False, error=repr(error))
    return out


def frame(run, index=0):
    p = Path(run) / f'images/rgb/{index:06d}.png' if run else None
    return Image.open(p).convert('RGB') if p and p.exists() else None


def metered(name, case, label):
    first = render(name, case, label)
    im = frame(first.get('run'))
    if im is None:
        return first
    a = np.asarray(im.convert('L'), dtype=np.float64) / 255; h, w = a.shape
    med = float(np.median(a[h // 10:-h // 10, w // 10:-w // 10])); first['metered_median'] = med
    key = case['key']; ev = math.log2(max(med, .01) / key) * 2.2   # display-referred approx (gamma)
    if abs(ev) <= .8:
        return first
    ev = max(-4., min(4., -ev))
    s = first['camera_settings']; t = float(s['ExposureS']) * 2 ** ev; iso = float(s['ISO']); n = float(s['Aperture'])
    while t > 1 / 30 and iso < 25600:
        t /= 2; iso *= 2
    second = render(name, case, label, exposure=dict(exposure_s=round(min(t, 1 / 30), 6), iso=int(iso), aperture=n))
    second.update(first_pass={k: first.get(k) for k in ('run', 'metered_median', 'camera_settings')}, metered_ev=round(ev, 2))
    return second if second.get('passed') else first


def compose(results, label, scale=.5):
    try:
        font = ImageFont.truetype('arial.ttf', 15)
    except OSError:
        font = ImageFont.load_default()
    tiles = []
    for r in results:
        im = frame(r.get('run'))
        tile = im.resize((int(960 * scale), int(540 * scale)), Image.LANCZOS) if im else Image.new('RGB', (int(960 * scale), int(540 * scale)), (90, 0, 0))
        lab = r.get('labels') or {}
        text = f"{r['name']}: {lab.get('time_class', '?')} sun {lab.get('sun_altitude_deg', '?')} | {lab.get('precipitation', '?')} {lab.get('ground', '')} | fog {lab.get('fog', '')} | {lab.get('cloud', '')}"
        d = ImageDraw.Draw(tile); d.rectangle([0, 0, 7 * len(text) + 10, 20], fill=(0, 0, 0)); d.text((5, 2), text, fill=(255, 255, 255), font=font)
        tiles.append(tile)
    cols = 2; rows = (len(tiles) + 1) // 2; w, h = tiles[0].size
    sheet = Image.new('RGB', (cols * (w + 4), rows * (h + 4)), (25, 25, 25))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (w + 4), (i // cols) * (h + 4)))
    path = OUT / f'weather_{label}.png'; sheet.save(path); return path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['sheet', 'clip', 'compose']); ap.add_argument('label'); ap.add_argument('--only', default='')
    a = ap.parse_args()
    summary = ROOT / 'reports/weather' / f'{a.label}.json'
    if a.mode == 'clip':
        case = dict(CASES['denver_rain']); case['args'] = ['--weather', 'rain']
        r = render('clip', case, a.label, duration=3.0, fps=24, samples=4, size=(960, 540))
        if r.get('run'):
            first = frame(r['run'])
            mp4 = OUT / f'weather_{a.label}.mp4'
            subprocess.run([shutil.which('ffmpeg') or 'ffmpeg', '-y', '-loglevel', 'error', '-framerate', '24', '-i', str(Path(r['run']) / 'images/rgb/%06d.png'),
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(mp4)], check=True)
            r['video'] = mp4.relative_to(ROOT).as_posix()
            frames = sorted((Path(r['run']) / 'images/rgb').glob('*.png'))
            arr = [np.asarray(Image.open(f).convert('L'), dtype=np.float64) for f in frames]
            r['frames'] = len(frames); r['mean_abs_frame_diff'] = float(np.mean([np.abs(x - y).mean() for x, y in zip(arr, arr[1:])])) if len(arr) > 1 else None
        summary.write_text(json.dumps(r, indent=1) + '\n'); print(json.dumps(r, indent=1)); return
    names = a.only.split(',') if a.only else list(CASES)
    results = json.loads(summary.read_text())['results'] if summary.exists() else []
    if a.mode == 'sheet':
        for name in names:
            results = [r for r in results if r['name'] != name]
            results.append(metered(name, CASES[name], a.label)); print(json.dumps(results[-1]), flush=True)
            summary.write_text(json.dumps(dict(label=a.label, results=results), indent=1) + '\n')
    order = {n: i for i, n in enumerate(CASES)}
    results.sort(key=lambda r: order.get(r['name'], 99))
    sheet = compose(results, a.label)
    summary.write_text(json.dumps(dict(label=a.label, results=results, sheet=sheet.relative_to(ROOT).as_posix()), indent=1) + '\n'); print(sheet)


if __name__ == '__main__':
    main()
