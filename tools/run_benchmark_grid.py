"""MIT. Render the fixed global benchmark views one UE job at a time and compose a grid.

Usage: run_benchmark_grid.py <views.json> <label> [--scene-suffix _classes_v3] [--only scene,...]
Writes reports/benchmark/<label>.json and reports/screenshots/progress/benchmark_<label>.png.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from run_coastal_optical_checks import processes  # noqa: E402

CLOUDS = 'cirrus'
VIEWS = ('near', 'far', 'nadir120', 'nadir1500')
PY = ROOT / '.venv/Scripts/python.exe'
OUT = ROOT / 'reports/screenshots/progress'


def render(case, view, suffix, label, exposure=.005):
    v = case['views'][view]; scene = case['scene'] + suffix
    report = ROOT / 'reports/benchmark' / f'{label}_{case["scene"]}_{view}.json'
    if report.exists():
        report.unlink()
    command = [str(PY), str(ROOT / 'tools/run_dataset_export.py'), '--scene', scene, '--runtime', '--expect-terrain-mode', 'runtime',
               '--duration', '.125', '--fps', '24', '--samples', '8', '--width', '1280', '--height', '720', '--count', '0',
               '--exposure', str(exposure), '--iso', '50', '--aperture', '8', '--utc', case['utc'], '--static-water',
               '--cloud-preset', ('clear' if view.startswith('nadir') else CLOUDS),  # nadir: clouds below the camera would hide the benchmarked ground
               '--cloud-quality', 'balanced', '--focal-length', str(v.get('focal_mm') or {'near': '24', 'far': '35'}.get(view, '24')),
               '--focus-distance', str(v['focus_m']), '--camera-position', *map(str, v['camera']), '--camera-look-at', *map(str, v['look_at']),
               '--stable-render-sampling', '--tree-root-audit', '--timeout', '1500', '--report', str(report)]
    live = [p for p in processes() if p['Name'].startswith('UnrealEditor')]
    if live:
        raise RuntimeError(f'Unreal already running: {live}')
    start = time.monotonic()
    code = subprocess.run(command, cwd=ROOT).returncode
    result = dict(scene=scene, view=view, exit_code=code, seconds=round(time.monotonic() - start, 1), report=report.relative_to(ROOT).as_posix())
    try:
        data = json.loads(report.read_text())
        result.update(passed=data.get('passed'), run=data['runs'][0] if data.get('runs') else None)
    except Exception as error:  # report missing: record the failure, keep going
        result.update(passed=False, error=repr(error))
    result['exposure_s'] = exposure
    return result


def robust(case, view, suffix, label, **kw):
    """Intermittent GPU hangs (VSM culling, DXGI_ERROR_DEVICE_HUNG) on heavy views: up to two automatic retries."""
    result = render(case, view, suffix, label, **kw); failures = []
    while not result.get('passed') and len(failures) < 2:
        failures.append({k: result.get(k) for k in ('exit_code', 'seconds')})
        result = render(case, view, suffix, label, **kw); result['retried_after'] = failures
    return result


def metered(case, view, suffix, label):
    """Deterministic two-pass metering: re-render once if the frame median is >1 EV off mid-grey."""
    result = robust(case, view, suffix, label)
    im = frame(result.get('run'))
    if im is None:
        return result
    import numpy as np
    a = np.asarray(im.convert('L'), dtype=np.float64) / 255
    h, w = a.shape; core = a[h // 10: -h // 10, w // 10: -w // 10]
    median = float(np.median(core)); result['metered_median'] = median
    if .25 <= median <= .62:
        return result
    clipped = float((a > .97).mean())
    ev = max(-3., min(3., 1.6 * np.log2(.42 / max(median, .02))))  # display-referred, so over-correct slightly
    if ev > 0:  # brightening: cap so that predicted post-correction clipping stays under 3% (sky over dark vegetation)
        while ev > .25 and float((np.minimum(1., a * 2 ** (ev / 2.2)) > .97).mean()) > .03:
            ev -= .25
    second = robust(case, view, suffix, label, exposure=round(.005 * 2 ** ev, 6))
    second.update(first_pass=result, metered_ev=ev)
    if not second.get('passed'):  # keep the unmetered frame rather than losing the view
        result.update(metering_failed=second); return result
    return second


def frame(run):
    path = Path(run) / 'images/rgb/000000.png' if run else None
    return Image.open(path).convert('RGB') if path and path.exists() else None


def compose(results, cases, label, scale=.3):
    try:
        font = ImageFont.truetype('arial.ttf', 18)
    except OSError:
        font = ImageFont.load_default()
    columns = [v for v in VIEWS if any(x['view'] == v for x in results)]
    w, h = int(1280 * scale), int(720 * scale)
    sheet = Image.new('RGB', (len(columns) * (w + 4), len(cases) * (h + 4)), (30, 30, 30))
    for row, case in enumerate(cases):
        for col, view in enumerate(columns):
            r = next((x for x in results if x['scene'].startswith(case['scene']) and x['view'] == view), None)
            im = frame(r.get('run')) if r else None
            tile = im.resize((w, h), Image.LANCZOS) if im else Image.new('RGB', (w, h), (90, 0, 0))
            d = ImageDraw.Draw(tile); text = f'{case["scene"]} {view}' + ('' if im else ' FAILED')
            d.rectangle([0, 0, 9 * len(text) + 10, 24], fill=(0, 0, 0)); d.text((5, 3), text, fill=(255, 255, 255), font=font)
            sheet.paste(tile, (col * (w + 4), row * (h + 4)))
    path = OUT / f'benchmark_{label}.png'; sheet.save(path); return path


def main():
    p = argparse.ArgumentParser(); p.add_argument('views'); p.add_argument('label'); p.add_argument('--scene-suffix', default='')
    p.add_argument('--only', default=''); p.add_argument('--compose-only', action='store_true')
    p.add_argument('--views-only', default='', help='comma list of views to render, appended to an existing label'); a = p.parse_args()
    wanted = a.views_only.split(',') if a.views_only else ['near', 'far']
    cases = json.loads(Path(a.views).read_text())['cases']
    if a.only:
        cases = [c for c in cases if c['scene'] in a.only.split(',')]
    summary_path = ROOT / 'reports/benchmark' / f'{a.label}.json'
    results = json.loads(summary_path.read_text())['results'] if (a.compose_only or a.views_only) and summary_path.exists() else []
    if not a.compose_only:
        for case in cases:
            for view in wanted:
                if view not in case['views']: continue
                results = [r for r in results if not (r['scene'].startswith(case['scene']) and r['view'] == view)]
                results.append(metered(case, view, a.scene_suffix, a.label)); print(json.dumps(results[-1]), flush=True)
                summary_path.write_text(json.dumps(dict(label=a.label, views=a.views, results=results), indent=2) + '\n')
    sheet = compose(results, cases, a.label)
    summary_path.write_text(json.dumps(dict(label=a.label, views=a.views, results=results, sheet=sheet.relative_to(ROOT).as_posix()), indent=2) + '\n')
    print(sheet)


if __name__ == '__main__':
    main()
