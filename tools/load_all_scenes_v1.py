"""MIT. Quick native load test of every prepared benchmark scene (*_classes_v3, *_lanes_v1, *_traffic_v3) in ONE Unreal job.

    .venv/Scripts/python.exe tools/ue_lock.py --label loadfix -- .venv/Scripts/python.exe tools/load_all_scenes_v1.py [--only substr,...] [--nullrhi]

Each scene: UnrealEditor -game -TTTest -TTCount=0 -TTDuration=.1 (D3D12, tiny offscreen window unless --nullrhi), so
scene validation, BuildScene, asset/material binding and the first rendered frames all run. A scene passes when the
process exits 0, the run started (TruthTracks: Recording to ...) and the log has none of the failure markers below; the
first failure line is reported. Render-integrity warnings (VSM overflow etc.) are listed separately (column `warn`), as the
load-test camera is the scene default, not a benchmark view.
Report: reports/load_all_scenes_v1.json (+ table on stdout). Exit 0 only when every scene passes.
"""
from tt_paths import UE_EDITOR  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import argparse
import datetime
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDITOR = str(UE_EDITOR)
PATTERN = re.compile(r'(_classes_v3|_lanes_v1|_traffic_v3)\.json$')
FAIL = ['TruthTracks: Scene rejected', 'TruthTracks: Cannot read scene pack', 'Geographic surroundings failed validation', 'GPU Crash',
        'GPU crash detected', 'Fatal error', 'Assertion failed', 'Failed to compile Material', 'Default Material will be used',
        'missing usage flag', '_KIT_MISSING', '_ASSET_MISSING', '_MATERIAL_MISSING', '_MASK_MISSING', '_ASSET_INVALID', '_INVALID ',
        '_REJECTED', 'LogTemp: Error:']
BENIGN = ['UnifiedErrorTest', 'FError that has been']
WARN = ['Non-Nanite Marking Job Queue overflow', 'One Pass Projection max lights overflow', 'Page Pool overflow', 'visible instances buffer overflow']


def first(text, needles):
    for line in text.splitlines():
        if any(n in line for n in needles) and not any(b in line for b in BENIGN):
            return line.strip()[:300]
    return None


def num(pattern, text):
    m = re.findall(pattern, text)
    return float(m[-1]) if m else None


def peak_working_set_mb(proc):
    """Peak working set of the (exited) Unreal process, read through the Popen handle (Windows)."""
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD), ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t), ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
    try:
        c = PMC(); c.cb = ctypes.sizeof(c)
        if ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(proc._handle)), ctypes.byref(c), c.cb):
            return round(c.PeakWorkingSetSize / 2 ** 20)
    except Exception:
        pass
    return None


NATIVE_DEFAULT_UTC = datetime.datetime(2026, 6, 21, 19, 0, tzinfo=datetime.timezone.utc)   # TruthSimulation.h EnvironmentUtc


def utc_args(scene):
    """A scene whose tide snapshot (prepared for its own date) does not cover the native default UTC cannot start a
    recording (TideCoverage). Load-test it at the middle of its own tide window instead of failing on the date."""
    try:
        tides = json.loads(scene.read_text(encoding='utf-8')).get('coastal_tides') or {}
    except (OSError, ValueError):
        return []
    samples = tides.get('samples') or []
    if tides.get('status') != 'ready' or len(samples) < 2:
        return []
    t0, t1 = float(samples[0][0]), float(samples[-1][0]); d = NATIVE_DEFAULT_UTC.timestamp()
    if t0 <= d and d + 60 <= t1:
        return []
    mid = datetime.datetime.fromtimestamp((t0 + t1) / 2 // 60 * 60, datetime.timezone.utc)
    return ['-TTUtc=' + mid.strftime('%Y-%m-%dT%H:%M:%SZ')]


def run(scene, nullrhi, stamp):
    log = ROOT / 'Saved/Logs' / f'loadall_{scene.stem}_{stamp}.log'
    rhi = ['-NullRHI'] if nullrhi else ['-windowed', '-ResX=320', '-ResY=200', '-RenderOffscreen']
    cmd = [EDITOR, str(ROOT / 'TruthTracks.uproject'), '/Game/Maps/TruthTracks', '-game', *rhi, '-unattended', '-nosound', '-nosplash',
           '-noxgeshadercompile', '-TTTest', '-TTCount=0', '-TTDuration=.1', '-TTScene=' + scene.as_posix(), '-abslog=' + log.as_posix(), *utc_args(scene)]
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        code = proc.wait(timeout=900)
    except subprocess.TimeoutExpired:
        proc.kill(); proc.wait(); code = 'timeout'
    peak_mb = peak_working_set_mb(proc)
    text = log.read_text(errors='replace') if log.exists() else ''
    started = 'TruthTracks: Recording to' in text
    error = first(text, FAIL)
    if not error and code != 0:
        error = first(text, ['TruthTracks: ']) if not started else f'exit code {code}'
    passed = code == 0 and started and not error
    return dict(scene=scene.stem, passed=passed, exit_code=code, started=started, seconds=round(time.time() - t0, 1),
                first_error=error or (None if passed else 'run did not start'), warn=first(text, WARN),
                peak_mb=peak_mb, load_map_s=num(r'Took ([\d.]+) seconds to LoadMap', text), facade_modules=num(r'TRUTHTRACKS_FACADES modules=(\d+)', text),
                log=log.relative_to(ROOT).as_posix())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only'); ap.add_argument('--nullrhi', action='store_true'); a = ap.parse_args()
    scenes = sorted(p for p in (ROOT / 'data/scenes').glob('*.json') if PATTERN.search(p.name))
    if a.only:
        keys = a.only.split(','); scenes = [p for p in scenes if any(k in p.stem for k in keys)]
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')
    rows = []
    for s in scenes:
        r = run(s, a.nullrhi, stamp); rows.append(r)
        print(f"{'PASS' if r['passed'] else 'FAIL'} {r['scene']:<55} {r['seconds']:>6}s {r['peak_mb'] or 0:>7}MB  {r['first_error'] or ''}", flush=True)
    report = dict(schema='truthtracks_load_all_scenes_v1', stamp=stamp, rhi='null' if a.nullrhi else 'd3d12', passed=all(r['passed'] for r in rows),
                  scenes=len(rows), failed=[r['scene'] for r in rows if not r['passed']], results=rows)
    out = ROOT / 'reports' / ('load_all_scenes_v1.json' if not a.only else f'load_all_scenes_v1_partial_{stamp}.json')
    out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(dict(passed=report['passed'], scenes=len(rows), failed=report['failed'], report=out.relative_to(ROOT).as_posix())))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
